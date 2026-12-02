"""W5: torch.autograd.Function 封装的判据.

依赖两个还没落地的东西, 所以每条都按用例 skip:
  - ops/triton/combine_autograd.py (CombineFunction)
  - combine_backward(..., need_dzp=...)

容差与 make 全部复用 tests/test_combine_backward.py, 避免两份口径漂移.
"""
import inspect

import torch
import pytest

from ops.triton.combine import combine_tokens
from reference.combine_backward_ref import combine_backward_autograd
from tests.test_combine_backward import _eps_out, _max_ratio, grad_bounds, make

def _auto():
    return pytest.importorskip("ops.triton.combine_autograd",
                               reason="waiting for ops/triton/combine_autograd.py")

def _kb():
    return pytest.importorskip("ops.triton.combine_backward", 
                               reason="waiting for ops/triton/combine_backward.py")

def _has_need_dzp():
    return "need_dzp" in inspect.signature(_kb().combine_backward).parameters

SHAPES = [(1, 2, 3), (37, 5, 2047), (256, 8, 128)]
SHAPE_IDS = ["T1K2H3", "T37K5H2047", "T256K8H128"]
DTYPES = [torch.bfloat16, torch.float32]
DTYPE_IDS = ["bf16", "fp32"]

@pytest.mark.parametrize("T,K,H", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_forward_bitwise(T, K, H, dtype):
    """Function.forward与combine_tokens位级相等"""
    ca = _auto()
    Zp, pos, a, _ = make(T, K, H, dtype=dtype, seed=21)
    Y = ca.CombineFunction.apply(Zp, pos, a)
    ref = combine_tokens(Zp, pos, a)
    assert Y.shape == ref.shape and Y.dtype == ref.dtype
    assert torch.equal(Y, ref), "forward不是位级相等"

@pytest.mark.parametrize("rz,ra", [(True, True), (True, False), (False, True), (False, False)],
                         ids=["Zp+a", "onlyZp", "onlyA", "none"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_grad_matches_reference(rz, ra, dtype):
    "检测need_da need_dzp是否正常"
    ca = _auto()
    T, K, H = 64, 8, 256
    Zp, pos, a, dY = make(T, K, H, dtype=dtype, seed=23)
    Zp = Zp.clone().detach().requires_grad_(rz)
    a = a.clone().detach().requires_grad_(ra)

    Y = ca.CombineFunction.apply(Zp, pos, a)
    
    # allow_unused参数只让没有参与梯度训练的向量不报错，torch.autograd.grad()inputs需要是全部开启梯度求导的向量
    if not rz and not ra:
        assert Y.requires_grad is False
        assert Y.grad_fn is None
        return
    assert Y.requires_grad is True
    Y.backward(dY)
    gZ, ga = Zp.grad, a.grad

    if rz:
        assert gZ is not None
    else:
        assert gZ is None
    if ra:
        assert ga is not None
    else:
        assert ga is None

    dZp_r, da_r = combine_backward_autograd(Zp.detach(), pos, a.detach(), dY)
    b_da, b_dzp = grad_bounds(Zp.detach(), pos, a.detach(), dY, 
                              ga if ra else a, gZ if rz else Zp)
    # 参考的精度不等于da dzp本身精度 这里边界变成fp32精度 在bf16下失去判断正确性

    if rz:
        assert gZ is not None and gZ.shape == Zp.shape and gZ.dtype == Zp.dtype
        e = (gZ.to(torch.float64) - dZp_r.to(torch.float64)).abs()
        assert (e <= b_dzp).all(), f"dZp 超界 max_ratio={_max_ratio(e, b_dzp):.3f}"
    else:
        assert gZ is None, "未请求 Zp 的梯度却返回了值"

    if ra:
        assert ga is not None and ga.shape == a.shape and ga.dtype == a.dtype
        e = (ga.to(torch.float64) - da_r.to(torch.float64)).abs()
        assert (e <= b_da).all(), f"da 超界 max_ratio={_max_ratio(e, b_da):.3f}"
    else:
        assert ga is None, "未请求 a 的梯度却返回了值"

def test_needs_input_grad_mapping(monkeypatch):
    """ctx.needs_input_grad需映射成need_dzp/need_da两个开关"""
    ca = _auto()
    if not _has_need_dzp():
        pytest.skip("combine_backward还无need_dzp参数")

    calls = []
    real = ca.combine_backward

    def spy(Zp, pos, a, dY, **kw):
        calls.append((kw.get("need_dzp"), kw.get("need_da")))
        return real(Zp, pos, a, dY, **kw)

    monkeypatch.setattr(ca, "combine_backward", spy)
    T, K, H = 32, 4, 128
    Zp, pos, a, dY = make(T, K, H, dtype=torch.bfloat16, seed=29)

    a1 = a.clone().detach().requires_grad_(True)
    Y1 = ca.CombineFunction.apply(Zp.clone().detach(), pos, a1)
    Y1.backward(dY)
    assert calls[-1] == (False, True), f"只对a求导的时候(False, True)实际上{calls[-1]}"

    Zp2 = Zp.clone().detach().requires_grad_(True)
    Y2 = ca.CombineFunction.apply(Zp2, pos, a.clone().detach())
    Y2.backward(dY)
    assert calls[-1] == (True, False), f"只对Zp求导的时候(True, False)实际上{calls[-1]}"

def test_saved_tensors_audit():
    """只对 Zp 求导时 计算图上不应该保存 Zp"""
    ca = _auto()
    T, K, H = 64, 8, 256
    Zp, pos, a, dY = make(T, K, H, dtype=torch.bfloat16, seed=27)
    Zp = Zp.clone().detach().requires_grad_(True)
    a = a.clone().detach()

    saved = []

    def pack(t):
        saved.append(tuple(t.shape))  # 只存shape 顺便避免持有张量引用
        return t

    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        Y = ca.CombineFunction.apply(Zp, pos, a)
        Y.backward(dY)

    same_shape = [s for s in saved if s == tuple(Zp.shape)]
    assert not same_shape, (
        f"只对 Zp 求导却保存了与 Zp 同形状的张量: {same_shape} (共 {len(saved)} 个保存项)"
    )

def test_no_double_backward():
    """backward不支持二阶导 必须报错"""
    ca = _auto()
    T, K, H = 16, 4, 128
    Zp, pos, a, dY = make(T, K, H, dtype=torch.float32, seed=31)
    a = a.clone().detach().requires_grad_(True)

    Y = ca.CombineFunction.apply(Zp, pos, a)
    (ga, ) = torch.autograd.grad(Y, [a], dY, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(ga.sum(), a)

def test_full_cover_uses_empty_not_zeros(monkeypatch):
    """full_cover=True 时 dZp 必须走 empty 而非 zeros(否则写流量翻倍), 且对照 full_cover=False 确有清零."""
    kb = _kb()
    Zp, pos, a, dY = make(64, 8, 256, dtype=torch.bfloat16, seed=51)
    dzp_shape = tuple(Zp.shape)
    calls = {"zeros": 0, "empty": 0}
    import torch as _t

    real_z, real_zl = _t.zeros, _t.zeros_like
    real_e, real_el = _t.empty, _t.empty_like

    def _wrap(fn, key):
        def inner(*args, **kwargs):
            out = fn(*args, **kwargs)
            if tuple(out.shape) == dzp_shape:
                calls[key] += 1
            return out
        return inner

    monkeypatch.setattr(_t, "zeros", _wrap(real_z, "zeros"))
    monkeypatch.setattr(_t, "zeros_like", _wrap(real_zl, "zeros"))
    monkeypatch.setattr(_t, "empty", _wrap(real_e, "empty"))
    monkeypatch.setattr(_t, "empty_like", _wrap(real_el, "empty"))

    calls.update(zeros=0, empty=0)
    d_ref, _ = kb.combine_backward(Zp, pos, a, dY, full_cover=False)
    assert calls["zeros"] >= 1 and calls["empty"] == 0, (
        f"full_cover=False 时 dZp 应走 zeros, 实际 {calls}"
    )

    calls.update(zeros=0, empty=0)
    d_fast, _ = kb.combine_backward(Zp, pos, a, dY, full_cover=True)
    assert calls["zeros"] == 0 and calls["empty"] >= 1, (
        f"full_cover=True 时 dZp 应走 empty 且不得清零, 实际 {calls}"
    )
    assert torch.equal(d_ref, d_fast), "省 memset 不该改变 dZp 的值(双射前提下)"


def test_noncontiguous_dy_and_padding_rows():
    """非连续 dY 与含 padding 行的 Zp 通过 autograd 反传: 结果匹配参考且未引用行梯度为 0."""
    ca = _auto()
    T, K, H = 32, 4, 128
    tk_pad = T * K + 15
    g = torch.Generator().manual_seed(53)
    Zp_base = torch.randn(tk_pad, H, generator=g).to(torch.device("cuda")).to(torch.bfloat16)
    used = torch.randperm(tk_pad, generator=g)[: T * K]
    pos = used.reshape(T, K).to(torch.device("cuda")).to(torch.int32)
    a_base = torch.randn(T, K, generator=g).to(torch.device("cuda")).to(torch.float32)
    dY_nc = torch.randn(H, T, generator=g).to(torch.device("cuda")).to(torch.bfloat16).t()
    assert not dY_nc.is_contiguous()

    Zp = Zp_base.clone().detach().requires_grad_(True)
    a = a_base.clone().detach().requires_grad_(True)
    Y = ca.CombineFunction.apply(Zp, pos, a)
    Y.backward(dY_nc)

    dZp_r, da_r = combine_backward_autograd(Zp_base, pos, a_base, dY_nc.contiguous())
    b_da, b_dzp = grad_bounds(Zp_base, pos, a_base, dY_nc.contiguous(), a.grad, Zp.grad)
    e_da = (a.grad.to(torch.float64) - da_r.to(torch.float64)).abs()
    e_dzp = (Zp.grad.to(torch.float64) - dZp_r.to(torch.float64)).abs()
    assert (e_da <= b_da).all(), f"非连续 dY 下 da 超界 max_ratio={_max_ratio(e_da, b_da):.3f}"
    assert (e_dzp <= b_dzp).all(), f"非连续 dY 下 dZp 超界 max_ratio={_max_ratio(e_dzp, b_dzp):.3f}"

    mask = torch.ones(tk_pad, dtype=torch.bool, device=Zp.device)
    mask[used.to(Zp.device).long()] = False
    assert (Zp.grad[mask] == 0).all(), "autograd 下未被 pos 引用的 padding 行梯度应为 0"
