"""W5: 整层 MoE 反向验证 — 固定路由与 Router 参与梯度分离对账.

把 W3(organize_tokens) + W5(PermuteFunction + CombineFunction) 与 SwiGLU Experts 串起,
对照 W1 的独立高精度 MoEReference(float64) 核对:
  1. 固定路由(含空专家与对齐 padding): Y / dX_expert / da / 全部专家参数梯度
  2. Router 参与梯度(避开 top-k 切换点, 覆盖 norm_topk_prob=False/True):
     - X.grad / Router 权重梯度 / 专家权重梯度
     - Σ_e dlogits[t, e] == 0 (softmax 平移不变性)
     - 不重归一化时未选中专家 logit 仍有梯度; 重归一化时未选中专家 logit 梯度为 0
  3. 支路分解: dX_total == dX_expert + dX_router
  4. Top-1 重归一化边界: combine 局部 da 非零, 但 Router 权重梯度为 0
"""
import copy
import torch
import torch.nn.functional as F
import pytest

from ops.triton.combine_autograd import combine
from ops.triton.permute_autograd import permute
from ops.triton.pipeline import organize_tokens
from reference.moe_ref import MoEReference

DEV = torch.device("cuda")

def _assert_close_scaled(got: torch.Tensor, ref: torch.Tensor, tol: float, name: str):
    """按参考梯度量级缩放的绝对误差界(不用逐元素 rtol, 避免接近 0 的元素假红)
        VS torch.allclose()"""
    err = (got.to(torch.float64) - ref.to(torch.float64)).abs().max().item()
    scale = ref.to(torch.float64).abs().max().item() + 1e-12
    assert err <= tol * scale, f"{name} 超界: max_err={err:.3e}, scale={scale:.3e}, ratio={err / scale:.3e} > {tol}"

def _clone_experts(ref_experts, dtype: torch.dtype):
    """从float64ref复制一份指定精度的ExpertsMLP"""
    experts = copy.deepcopy(ref_experts).to(device=DEV, dtype=dtype) # deepcopy非原地修改 vs .to()
    experts.zero_grad(set_to_none=True)
    return experts

def _triton_moe_fixed(X, expert_ids, weights, experts, E: int, B: int = 4):
    """triton organize_tokens -> PermuteFunction -> Experts -> CombineFunction"""
    K = expert_ids.shape[1]
    layout, _ = organize_tokens(expert_ids, X.detach(), B=B, E=E)
    tk_pad = int(layout.tk_pad.item())
    perm = layout.perm[:tk_pad].contiguous()
    pos = layout.pos

    Xp = permute(X, perm, pos, K)

    offs = layout.offsets.cpu().tolist()
    chunks = []
    for e in range(E):
        s, t = offs[e], offs[e + 1]
        if t > s:
            chunks.append(experts.experts[e](Xp[s:t]))
    Zp = torch.cat(chunks, dim=0)

    Y = combine(Zp, pos, weights)
    return Y, Zp, layout

@pytest.mark.parametrize(
    "dtype,tol",
    [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)],
    ids=["fp32", "bf16"],
)
def test_fixed_routing_moe_backward(dtype, tol):
    """固定路由(含空专家 e=3 与块对齐 padding): 核对 Y / dX / da / 全部专家参数梯度"""
    T, H, I, E, K, B = 16, 32, 48, 4, 2, 4
    torch.manual_seed(101)
    ref = MoEReference(E, H, I, top_k=K, norm_topk_prob=False, 
                       dtype=torch.float64, device=DEV)
    experts = _clone_experts(ref.experts, dtype)

    g = torch.Generator().manual_seed(102)
    X0 = torch.randn(T, H, generator=g).to(DEV)
    expert_ids = torch.stack(
        [torch.randperm(3, generator=g)[:K] for _ in range(T)], dim=0
    ).to(DEV, dtype=torch.int32) # [torch.Tensor, ...]直接torch.tensor会报错
    a0 = torch.rand(T, K, generator=g).to(DEV) + 0.1
    dY0 = torch.randn(T, H, generator=g).to(DEV)

    # triton
    X = X0.to(dtype).detach().requires_grad_(True)
    a = a0.to(torch.float32).detach().requires_grad_(True)
    Y, _, layout = _triton_moe_fixed(X, expert_ids, a, experts, E=E, B=B)
    assert int(layout.counts[3].item()) == 0, "专家3应该无token"
    Y.backward(dY0.to(dtype))

    # fp64 ref
    X_r = X0.to(torch.float64).detach().requires_grad_(True)
    a_r = a0.to(torch.float64).detach().requires_grad_(True)
    Y_r, _ = ref.forward_fixed(X_r, expert_ids.long(), a_r)
    Y_r.backward(dY0.to(torch.float64))

    _assert_close_scaled(Y, Y_r, tol, "Y")
    _assert_close_scaled(X.grad, X_r.grad, tol, "dX_expert")
    _assert_close_scaled(a.grad, a_r.grad, tol, "da")

    for e in range(E):
        for (name, p), (_, p_r) in zip(
            experts.experts[e].named_parameters(),
            ref.experts.experts[e].named_parameters(),
        ):
            if e == 3:
                assert p.grad is None, f"空专家 3 {name}不应该受到梯度"
            else:
                assert p.grad is not None
                _assert_close_scaled(p.grad, p_r.grad, tol, f"expert[{e}].{name}")

@pytest.mark.parametrize("norm_topk_prob", [False, True], ids=["unnorm", "renorm"])
def test_router_in_the_loop_backward(norm_topk_prob):
    """Router 参与梯度(避开 top-k 切换点) 防止K和K+1差距过小因为舍入改变顺序 
    核对 dX / dW_router / dW_expert 与 softmax 性质"""
    T, H, I, E, K, B = 16, 32, 48, 4, 2, 4
    torch.manual_seed(201)
    ref = MoEReference(E, H, I, top_k=K, norm_topk_prob=norm_topk_prob,
                       dtype=torch.float64, device=DEV)
    experts = _clone_experts(ref.experts, torch.float32)
    gate = copy.deepcopy(ref.gate).to(device=DEV, dtype=torch.float32)

    g = torch.Generator().manual_seed(202)
    X0 = torch.randn(T, H, generator=g).to(DEV)
    dY0 = torch.randn(T, H, generator=g).to(DEV)

    # fp64 ref
    X_r = X0.to(torch.float64).detach().requires_grad_(True)
    Y_r, _, ids_r, _, logits_r = ref.forward_router(X_r)
    top_vals, _ = torch.sort(logits_r.detach(), dim=-1, descending=True)
    assert (top_vals[:, K - 1] - top_vals[:, K]).min().item() > 1e-2, "样例离 top-k 切换点过近"
    logits_r.retain_grad()
    Y_r.backward(dY0.to(torch.float64))

    # triton
    X = X0.to(torch.float32).detach().requires_grad_(True)
    logits = gate(X)
    logits.retain_grad()
    probs = F.softmax(logits, dim=-1)
    weights, ids = torch.topk(probs, K, dim=-1)
    if norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    assert torch.equal(ids, ids_r), "fp32 与 fp64 的 top-k 选择应一致(避开切换点)"

    Y, _, _ = _triton_moe_fixed(X, ids.to(torch.int32), weights, experts, E=E, B=B)
    Y.backward(dY0.to(torch.float32))

    tol = 1e-5
    _assert_close_scaled(Y, Y_r, tol, "Y")
    _assert_close_scaled(X.grad, X_r.grad, tol, "dX(expert+router)")
    _assert_close_scaled(gate.weight.grad, ref.gate.weight.grad, tol, "dW_router")
    for e in range(E):
        for (name, p), (_, p_r) in zip(
            experts.experts[e].named_parameters(),
            ref.experts.experts[e].named_parameters(),
        ):
            if p_r.grad is None:
                assert p.grad is None
            else:
                _assert_close_scaled(p.grad, p_r.grad, tol, f"expert[{e}].{name}")

    # softmax平移不变性 每个token的logits梯度之和为0
    assert logits.grad.sum(dim=-1).abs().max().item() < 1e-5, "softmax logit梯度之和应为0"

    # 未选中专家梯度未归一化时不为0 归一化后为0
    selected = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, ids, True)
    unselected_max = logits.grad[~selected].abs().max().item()
    if norm_topk_prob:
        assert unselected_max < 1e-6, f"重归一化时未选中 logit 梯度应为 0, 实际 {unselected_max}"
    else:
        assert unselected_max > 1e-4, f"不重归一化时未选中 logit 梯度应非零, 实际 {unselected_max}"

def test_dx_equals_expert_plus_router_decomposition():
    """dX = dX_expert + dX_router"""
    T, H, I, E, K, B = 12, 32, 48, 4, 2, 4
    torch.manual_seed(301)
    ref = MoEReference(E, H, I, top_k=K, norm_topk_prob=False, 
                       dtype=torch.float32, device=DEV)
    g = torch.Generator().manual_seed(302)
    X0 = torch.randn(T, H, generator=g).to(DEV)
    dY0 = torch.randn(T, H, generator=g).to(DEV)

    def run(detach_weights: bool, detach_zp: bool):
        X = X0.clone().detach().requires_grad_(True)
        logits = ref.gate(X)
        weights, ids = torch.topk(F.softmax(logits, dim=-1), K, dim=-1)
        w_in = weights.detach() if detach_weights else weights

        layout, _ = organize_tokens(ids.to(torch.int32), X.detach(), B=B, E=E)
        tk_pad = int(layout.tk_pad.item())
        Xp = permute(X, layout.perm[:tk_pad].contiguous(), layout.pos, K)

        offs = layout.offsets.cpu().tolist()
        Zp = torch.cat(
            [ref.experts.experts[e](Xp[offs[e] : offs[e + 1]])
             for e in range(E) if offs[e + 1] > offs[e]],
             dim=0,
        )
        z_in = Zp.detach() if detach_zp else Zp
        Y = combine(z_in, layout.pos, w_in)
        Y.backward(dY0)
        return X.grad.clone()

    dX_total = run(detach_weights=False, detach_zp=False)
    dX_expert = run(detach_weights=True, detach_zp=False)
    dX_router = run(detach_weights=False, detach_zp=True)

    assert dX_router.abs().max().item() > 1e-4, "router梯度不应为0"
    _assert_close_scaled(dX_total, dX_expert + dX_router, 1e-5, 
                         "dX_total vs dX_expert+dX_router")

def test_router_top1_renorm_zero_router_grad():
    """top-1使得weights恒为1 router梯度为0"""
    T, H, I, E, K, B = 12, 32, 48, 4, 1, 4
    torch.manual_seed(401)
    ref = MoEReference(E, H, I, top_k=K, norm_topk_prob=True, 
                       dtype=torch.float32, device=DEV)
    g = torch.Generator().manual_seed(402)
    X = torch.randn(T, H, generator=g).to(DEV).requires_grad_(True)
    dY = torch.randn(T, H, generator=g).to(DEV)

    logits = ref.gate(X)
    weights, ids = torch.topk(F.softmax(logits, dim=-1), K, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    Y, _, _ = _triton_moe_fixed(X, ids.to(torch.int32), weights, ref.experts, E=E, B=B)
    Y.backward(dY)

    assert ref.gate.weight.grad is not None
    assert ref.gate.weight.grad.abs().max().item() < 1e-6, "Top-1 重归一化 Router 梯度应为 0"
    assert X.grad.abs().max().item() > 1e-4, "专家支路对X的梯度应该为非0"