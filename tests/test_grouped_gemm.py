import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from ops.triton.grouped_gemm import (
    GroupedMMFunction, grouped_gemm_dw, 
    grouped_gemm_fwd, triton_grouped_mm
    )
from ops.triton.pipeline import build_gpu_layout

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

def _ref_grouped_mm(x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor):
    """grouped_mm pytorch ref"""
    offs = offsets.detach().cpu().tolist()
    M_cap = x.shape[0]
    N = w.shape[2]
    tk_pad = offs[-1]
    chunks = []
    for e in range(len(offs) - 1):
        s, en = offs[e], offs[e + 1]
        if en > s:
            chunks.append(x[s:en] @ w[e])
    out_valid = torch.cat(chunks, dim=0) if chunks else x.new_empty((0, N))
    if tk_pad < M_cap:
        pad = torch.zeros((M_cap - tk_pad, N), dtype=x.dtype, device=x.device)
        return torch.cat([out_valid, pad], dim=0)
    return out_valid

def _make_layout_and_inputs(
        T: int, K_top: int, E: int, H: int, N: int,
        block_size: int, dtype: torch.dtype, 
        skew: str = "uniform", seed: int = 42,
):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    if skew == "uniform":
        expert_ids = torch.randint(0, E, (T, K_top), device=dev, generator=g, dtype=torch.int32)
    elif skew == "empty_edges":
        assert E >= 4
        expert_ids = torch.randint(1, E - 1, (T, K_top), device=dev, generator=g, dtype=torch.int32)
    elif skew == "single_hot":
        expert_ids = torch.full((T, K_top), 1, device=dev, dtype=torch.int32)
    else:
        raise ValueError(f"unknown skew={skew}")

    layout = build_gpu_layout(expert_ids, block_size, E)
    M_cap = layout.perm.shape[0]
    tk_pad = int(layout.tk_pad.item())

    x = torch.randn((M_cap, H), device=dev, dtype=dtype, generator=g) * 0.5
    w = torch.randn((E, H, N), device=dev, dtype=dtype, generator=g) * 0.5
    dy = torch.randn((M_cap, N), device=dev, dtype=dtype, generator=g) * 0.5
    dy[tk_pad:] = 0.0
    return layout, x, w, dy, tk_pad

def _peak_tol(ref: torch.Tensor, dtype: torch.dtype, K_reduce: int): 
    """无逐元素rtol"""
    peak = max(1.0, float(ref.detach().float().abs().max().item()))
    if dtype == torch.float32:
        return peak * (K_reduce * 1e-6 + 2e-5)
    return peak * 3e-2

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("H,N,B", [(64, 128, 16), (48, 96, 16), (37, 53, 16), (64, 128, 32)])
def test_forward_parity(dtype, H, N, B):
    """检验grouped_gemm_fwd"""
    layout, x, w, _, tk_pad = _make_layout_and_inputs(
        T=64, K_top=2, E=8, H=H, N=N, block_size=B, dtype=dtype, skew="uniform", seed=101
    )
    out = grouped_gemm_fwd(x, w, layout.block_to_expert, layout.tk_pad, B)
    ref = _ref_grouped_mm(x, w, layout.offsets)

    assert out[:tk_pad].isfinite().all()
    diff = (out[:tk_pad].float() - ref[:tk_pad].float()).abs().max().item()
    tol = _peak_tol(ref[:tk_pad], dtype, H)
    assert diff <= tol, f"fwd diff={diff:.3e} > tol={tol:.3e} (dtype={dtype}, H={H}, N={N}, B={B})"

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("skew", ["uniform", "empty_edges", "single_hot"])
def test_autograd_dx_dw_and_empty_experts(dtype, skew):
    """检验grouped_gemm_bwd + 空专家梯度为0"""
    E, H, N, B = 8, 64, 128, 16
    layout, x0, w0, dy, tk_pad = _make_layout_and_inputs(
        T=48, K_top=2, E=E, H=H, N=N, block_size=B, dtype=dtype, skew=skew, seed=202
    )

    x_tri = x0.clone().requires_grad_(True)
    w_tri = w0.clone().requires_grad_(True)
    y_tri = triton_grouped_mm(x_tri, w_tri, layout.block_to_expert,
                              layout.offsets, layout.tk_pad, B)
    y_tri.backward(dy)

    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    y_ref = _ref_grouped_mm(x_ref, w_ref, layout.offsets)
    y_ref.backward(dy)

    assert y_tri[:tk_pad].isfinite().all()
    assert x_tri.grad[:tk_pad].isfinite().all()
    assert w_tri.grad.isfinite().all()

    diff_y = (y_tri[:tk_pad].float() - y_ref[:tk_pad].float()).abs().max().item()
    diff_dx = (x_tri.grad[:tk_pad].float() - x_ref.grad[:tk_pad].float()).abs().max().item()
    diff_dw = (w_tri.grad.float() - w_ref.grad.float()).abs().max().item()

    assert diff_y <= _peak_tol(y_ref[:tk_pad], dtype, H), f"{skew} {dtype} y diff={diff_y:.3e}"
    assert diff_dx <= _peak_tol(x_ref.grad[:tk_pad], dtype, N), f"{skew} {dtype} dx diff={diff_dx:.3e}"
    assert diff_dw <= _peak_tol(w_ref.grad, dtype, tk_pad), f"{skew} {dtype} dw diff={diff_dw:.3e}"

    counts = layout.counts.cpu().tolist()
    for e, c in enumerate(counts):
        if c == 0: 
            assert w_tri.grad[e].abs().max().item() == 0.0, f"empty expert {e} grad != 0"

@pytest.mark.parametrize("req_x, req_w", [(True, False), (False, True), (False, False)])
def test_partial_needs_input_grad(req_x, req_w):
    """无需梯度时grad应为None"""
    layout, x0, w0, dy, tk_pad = _make_layout_and_inputs(
        T=32, K_top=2, E=4, H=32, N=64, block_size=16, dtype=torch.bfloat16, seed=303
    )
    x = x0.clone().requires_grad_(req_x)
    w = w0.clone().requires_grad_(req_w)
    y = triton_grouped_mm(x, w, layout.block_to_expert, layout.offsets,
                          layout.tk_pad, 16)
    if req_x or req_w:
        y.backward(dy.float()) # 验证backward自动对齐dtype
    assert (x.grad is not None) == req_x
    assert (w.grad is not None) == req_w

def test_determinism_bitwise_repeat():
    """重复输入结果一致"""
    layout, x0, w0, dy, tk_pad = _make_layout_and_inputs(
        T=64, K_top=2, E=8, H=64, N=128, block_size=16, dtype=torch.bfloat16, seed=404
    )
    results = []
    for _ in range(2):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        y = triton_grouped_mm(x, w, layout.block_to_expert, 
                              layout.offsets, layout.tk_pad, 16)
        y.backward(dy)
        results.append((y[:tk_pad].detach().clone(), x.grad[:tk_pad].clone(), w.grad.clone()))

    assert torch.equal(results[0][0], results[1][0]), "forward not bitwise deterministic"
    assert torch.equal(results[0][1], results[1][1]), "dX not bitwise deterministic"
    assert torch.equal(results[0][2], results[1][2]), "dW not bitwise deterministic"

def test_zero_d2h_sync():
    """检测d2h优化结果"""
    layout, x0, w0, dy, _ = _make_layout_and_inputs(
        T=128, K_top=4, E=16, H=256, N=512, block_size=16, dtype=torch.bfloat16, seed=505
    )
    for _ in range(2):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        y = triton_grouped_mm(x, w, layout.block_to_expert, 
                              layout.offsets, layout.tk_pad, 16)
        y.backward(dy)
    torch.cuda.synchronize()

    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        y = triton_grouped_mm(x, w, layout.block_to_expert, 
                              layout.offsets,layout.tk_pad, 16)
        y.backward(dy)
        torch.cuda.synchronize()

    d2h = sum(e.counts for e in prof.key_averages() if " DtoH" in e.key)
    assert d2h == 0, f"expected 0 D2H copies in grouped_gemm fwd+bwd, got {d2h}"

