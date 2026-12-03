"""W5: PermuteFunction(torch.autograd.Function) 封装的判据.

覆盖:
- forward 与 permute_rows 位级相等
- requires_grad=True/False 下的梯度存在性与条件化误差界(独立 perm 参考)
- saved_tensors 审计: 计算图只保存 pos, 不得持有 X 或 Xp
- @once_differentiable: 二阶导必须报 RuntimeError
- 非连续 dXp + padding 行含 NaN 通过 autograd 反传不泄漏
- 接入下游非线性算子(含非零 padding 梯度)的链式反传对账
"""
import pytest
import torch

from ops.triton.permute import permute_rows
from ops.triton.permute_autograd import PermuteFunction, permute
from tests.test_combine_backward import _max_ratio
from tests.test_permute_backward import DEV, SHAPE_IDS, SHAPES, make_case, permute_grad_bound

DTYPES = [torch.bfloat16, torch.float32]
DTYPE_IDS = ["bf16", "fp32"]

def _ref_permute_forward(X: torch.Tensor, perm: torch.Tensor, K: int) -> torch.Tensor:
    """前向ref"""
    T = X.shape[0]
    valid = perm < T * K
    src_t = torch.where(valid, perm // K, torch.zeros_like(perm)).long()
    return torch.where(valid[:, None], X.index_select(0, src_t), 0.0)

@pytest.mark.parametrize("T,K,H", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_forward_bitwise(T, K, H, dtype):
    """PermuteFunction.forward和permute_rows位级相等"""
    _, perm, pos = make_case(T, K, H, extra_pad=13, dtype=dtype, seed=21)
    g = torch.Generator().manual_seed(22)
    X = torch.randn(T, H, generator=g).to(DEV, dtype=dtype)

    Xp = permute(X, perm, pos, K)
    ref = permute_rows(X, perm, K)
    assert Xp.shape == ref.shape and Xp.dtype == ref.dtype
    assert torch.equal(Xp, ref), "forward非位级相等"

@pytest.mark.parametrize("rx", [True, False], ids=["gradX", "noGrad"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_grad_matches_reference(rx, dtype):
    """验证grad开关"""
    T, K, H = 64, 8, 256
    dXp, perm, pos = make_case(T, K, H, extra_pad=17, dtype=dtype, seed=23)
    g = torch.Generator().manual_seed(24)
    X0 = torch.randn(T, H, generator=g).to(DEV, dtype=dtype)
    X = X0.clone().detach().requires_grad_(rx)

    Xp = PermuteFunction.apply(X, perm, pos, K)

    if not rx:
        assert Xp.requires_grad is False
        assert Xp.grad_fn is None
        return

    assert Xp.requires_grad is True
    Xp.backward(dXp)
    assert X.grad is not None and X.grad.shape == X.shape and X.grad.dtype == X.dtype

    X_ref = X0.detach().to(torch.float32).requires_grad_(True)
    Xp_ref = _ref_permute_forward(X_ref, perm, K)
    (dX_ref,) = torch.autograd.grad(Xp_ref, X_ref, dXp.to(torch.float32))

    bound = permute_grad_bound(dXp, pos, X.grad.dtype)
    err = (X.grad.to(torch.float64) - dX_ref.to(torch.float64)).abs()
    assert (err <= bound).all(), f"dX 超界 max_ratio={_max_ratio(err, bound):.3f}"

def test_saved_tensors_audit():
    """计算图只存pos"""
    T, K, H = 32, 4, 128
    dXp, perm, pos = make_case(T, K, H, extra_pad=13, dtype=torch.bfloat16, seed=27)
    X = torch.randn(T, H, device=DEV, dtype=torch.bfloat16, requires_grad=True)

    saved = []

    def pack(t):
        saved.append(tuple(t.shape))
        return t
    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        Xp = permute(X, perm, pos, K)
        Xp.backward(dXp)

    assert saved == [tuple(pos.shape)], f"应只保存 pos {tuple(pos.shape)}, 实际保存了: {saved}"

def test_no_double_backward():
    """二阶导报错"""
    T, K, H = 16, 4, 128
    dXp, perm, pos = make_case(T, K, H, extra_pad=7, dtype=torch.float32, seed=31)
    X = torch.randn(T, H, device=DEV, dtype=torch.float32, requires_grad=True)

    Xp = permute(X, perm, pos, K)
    (gx,) = torch.autograd.grad(Xp, [X], dXp, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(gx.sum(), X)

def test_noncontiguous_dxp_and_padding_nan():
    """非连续dxp且padding行含NaN autograd反转应该正常且不泄露NAN"""
    T, K, H = 32, 5, 128
    _, perm, pos = make_case(T, K, H, extra_pad=19, dtype=torch.bfloat16, seed=33)
    tk_pad = perm.shape[0]
    valid = perm < T * K

    g = torch.Generator().manual_seed(34)
    dXp_nc = torch.randn(H, tk_pad, generator=g).to(DEV, dtype=torch.bfloat16).t()# 转置
    assert not dXp_nc.is_contiguous()

    dXp_clean = dXp_nc.clone()
    dXp_clean[~valid] = 0.0
    dXp_nc[~valid] = float("nan")

    X = torch.randn(T, H, generator=g).to(DEV, dtype=torch.bfloat16).requires_grad_(True)
    Xp = permute(X, perm, pos, K)
    Xp.backward(dXp_nc)

    assert not torch.isnan(X.grad).any(), "padding的nan泄漏到了X.grad"

    X_ref = X.detach().to(torch.float32).requires_grad_(True)
    Xp_ref = _ref_permute_forward(X_ref, perm, K)
    (dX_ref,) = torch.autograd.grad(Xp_ref, X_ref, dXp_clean.contiguous().to(torch.float32))

    bound = permute_grad_bound(dXp_clean.contiguous(), pos, X.grad.dtype)
    err = (X.grad.to(torch.float64) - dX_ref.to(torch.float64)).abs()
    assert (err <= bound).all(), f"非连续 dXp 下 dX 超界 max_ratio={_max_ratio(err, bound):.3f}"

def test_chain_with_nonlinear_padding_grad():
    """接入下游silu(Xp + bias): padding中产生非零dXp时 X.grad与bias.grad与参考一致"""
    T, K, H = 32, 4, 128
    dXp_shape_holder, perm, pos = make_case(T, K, H, extra_pad=15, dtype=torch.float32, seed=37)
    g = torch.Generator().manual_seed(38)
    X0 = torch.randn(T, H, generator=g).to(DEV, dtype=torch.float32)
    bias0 = torch.randn(H, generator=g).to(DEV, dtype=torch.float32)
    G = torch.randn_like(dXp_shape_holder)

    X = X0.clone().detach().requires_grad_(True)
    bias = bias0.clone().detach().requires_grad_(True)
    Xp = permute(X, perm, pos, K)
    out = torch.nn.functional.silu(Xp + bias)
    (out * G).sum().backward()

    X_r = X0.clone().detach().requires_grad_(True)
    bias_r = bias0.clone().detach().requires_grad_(True)
    Xp_r = _ref_permute_forward(X_r, perm, K)
    Xp_r.retain_grad()
    out_r = torch.nn.functional.silu(Xp_r + bias_r)
    (out_r * G).sum().backward()

    valid = perm < T * K
    assert (Xp_r.grad[~valid] != 0).any()

    assert torch.equal(bias.grad, bias_r.grad), "下游参数 bias.grad 应与参考位级一致"
    bound = permute_grad_bound(Xp_r.grad, pos, X.grad.dtype)
    err = (X.grad.to(torch.float64) - X_r.grad.to(torch.float64)).abs()
    assert (err <= bound).all(), f"链式反传 dX 超界 max_ratio={_max_ratio(err, bound):.3f}"