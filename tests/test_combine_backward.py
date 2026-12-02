"""W5: combine backward 的判据.

分工:
  - reference 两条路径(autograd vs 闭式)互证: 证明解析式与索引用法一致
  - 两条路径各自与 float64 精确参考对照: 给出误差在不在条件化界内
  - gradcheck: 只验"公式"本身(fp64). reference 内部硬编码 float32,
    无法直接过 gradcheck, 所以这里用测试内的 fp64 复写同一公式
  - kernel 判据: ops/triton/combine_backward.py 落地后自动生效, 否则 skip

容差口径(承 W4): 有归约的维度用 (n·eps32 + eps_out)·Σ|项|·4; 逐元素路径只用 cast 误差.
禁止逐元素 rtol.
"""
import torch
import pytest

from reference.combine_backward_ref import combine_backward_autograd, combine_backward_closed_form, combine_backward_oracle

DEV = torch.device("cuda")
EPS32 = 2.0 ** -24
SAFETY = 4.0

def _eps_out(dtype):
    """输出dtype机器精度 1/2 ulp"""
    if dtype == torch.bfloat16:
        return 2.0 ** -8
    if dtype == torch.float16:
        return 2.0 ** -11
    return EPS32

def make(T, K, H, dtype=torch.bfloat16, seed=0):
    """pos和perm的双射性"""
    g = torch.Generator().manual_seed(seed)
    tk_pad = T * K
    Zp = torch.randn(tk_pad, H, generator=g).to(DEV).to(dtype)
    pos = torch.randperm(tk_pad, generator=g).reshape(T, K).to(DEV).to(torch.int32)
    a = torch.randn(T, K, generator=g).to(DEV).to(torch.float32)
    dY = torch.randn(T, H, generator=g).to(DEV).to(dtype)
    return Zp, pos, a, dY

def grad_bounds(Zp, pos, a, dY, out_da, out_dzp):
    """梯度边界计算"""
    p = pos.to(torch.long)
    z64 = Zp[p].to(torch.float64)
    dY64 = dY.to(torch.float64)
    H = Zp.shape[-1]

    S = (dY64[:, None, :] * z64).abs().sum(dim=-1)
    bound_da = (H * EPS32 + _eps_out(out_da.dtype)) * S * SAFETY

    mag = (a.to(torch.float64)[:, :, None] * dY64[:, None, :]).abs() # 先绝对值防止内部抵消
    rows = (2 * EPS32 + _eps_out(out_dzp.dtype)) * mag * SAFETY
    bound_dzp = torch.zeros(Zp.shape, dtype=torch.float64, device=Zp.device)
    bound_dzp.index_add_(0, p.reshape(-1), rows.reshape(-1, H))
    return bound_da, bound_dzp

def _max_ratio(err, bound):
    """全部为0的行按0处理避免除0"""
    r = torch.where(bound > 0, err / bound, torch.zeros_like(err))
    return r.max().item()

@pytest.mark.parametrize("T,K,H", [(4, 3, 7), (8, 2, 16), (37, 5, 31)],
                         ids=["T4K3H7", "T8K2H16", "T37K5H31"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_two_ref_paths_agree(T, K, H, dtype):
    """autograd与closed_form一致"""
    Zp, pos, a, dY = make(T, K, H, dtype=dtype, seed=1)
    dZp1, da1 = combine_backward_autograd(Zp, pos, a, dY)
    dZp2, da2 = combine_backward_closed_form(Zp, pos, a, dY)

    b_da, b_dzp = grad_bounds(Zp, pos, a, dY, da1, dZp1)
    e_da = (da1.to(torch.float64) - da2.to(torch.float64)).abs()
    e_dzp = (dZp1.to(torch.float64) - dZp2.to(torch.float64)).abs()

    assert (e_da <= b_da).all(), f"da越界 max_ratio={_max_ratio(e_da, b_da):.3f}"
    assert (e_dzp <= b_dzp).all(), f"dZp越界 max_ratio={_max_ratio(e_dzp, b_dzp):.3f}"

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32],
                         ids=lambda d: f"dtype{d}")
@pytest.mark.parametrize("which", ["autograd", "closed_form"],
                         ids=["autograd", "closed"])
def test_ref_matches_float64_oracle(dtype, which):
    """与float64精确参考对照"""
    T, K, H = 16, 4, 64
    Zp, pos, a, dY = make(T, K, H, dtype=dtype, seed=2)
    z_logical = Zp[pos.to(torch.long)]
    dz64, da64 = combine_backward_oracle(z_logical, a, dY)

    fn = combine_backward_autograd if which == "autograd" else combine_backward_closed_form
    dZp, da = fn(Zp, pos, a, dY)

    b_da, b_dzp = grad_bounds(Zp, pos, a, dY, da, dZp)

    e_da = (da.to(torch.float64) - da64).abs()
    assert (e_da <= b_da).all(), f"da vs oracle越界 max_rtio={_max_ratio(e_da, b_da):.3f}"

    dZp64 = torch.zeros(Zp.shape, dtype=torch.float64, device=Zp.device)
    dZp64.index_add_(0, pos.reshape(-1).to(torch.long), dz64.reshape(-1, H))
    e_dzp = (dZp.to(torch.float64) - dZp64).abs()
    assert (e_dzp <= b_dzp).all(), f"dZp vs oracle越界 max_ratio={_max_ratio(e_dzp, b_dzp):.3f}"

@pytest.mark.parametrize("T,K,H", [(3, 2, 5), (4, 3, 6)], ids=["T3K2H5", "T4K3H6"])
def test_gradcheck_formula_fp64(T, K, H):
    """fp64精度雅可比检验公式"""
    def fwd(Zp, pos, a):
        return (Zp[pos.to(torch.long)] * a[:, :, None]).sum(dim=1)

    def bwd(Zp, pos, a, dY):
        Hh = Zp.shape[-1]
        dZp = torch.zeros_like(Zp)
        dZp.index_add_(0, pos.reshape(-1).to(torch.long),
                       (a[:, :, None] * dY[:, None, :]).reshape(-1, Hh))
        da = (dY[:, None, :] * Zp[pos.to(torch.long)]).sum(dim=-1)
        return dZp, da

    class _F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, Zp, a):
            ctx.save_for_backward(Zp, pos, a)
            return fwd(Zp, pos, a)

        @staticmethod
        def backward(ctx, dY):
            Zp_, pos_, a_ = ctx.saved_tensors
            dZp, da = bwd(Zp_, pos_, a_, dY)
            return dZp, da

    g = torch.Generator().manual_seed(7)
    tk_pad = T * K
    Zp = torch.randn(tk_pad, H, generator=g, dtype=torch.float64).to(DEV)
    pos = torch.randperm(tk_pad, generator=g).reshape(T, K).to(DEV).to(torch.int32)
    a = torch.rand(T, K, generator=g, dtype=torch.float64).to(DEV)
    Zp.requires_grad_(True)
    a.requires_grad_(True)

    assert torch.autograd.gradcheck(lambda u, v: _F.apply(u, v), (Zp, a),
                                    eps=1e-6, atol=1e-5, rtol=1e-4, nondet_tol=0.0)

def test_dzp_untouched_rows_stay_zero():
    """只有被引用的行有梯度，其余不能写脏值"""
    T, K, H = 4, 3, 5
    tk_pad = 32
    g = torch.Generator().manual_seed(3)
    Zp = torch.randn(tk_pad, H, generator=g).to(DEV).to(torch.bfloat16)
    used = torch.randperm(tk_pad, generator=g)[:T * K].to(DEV)
    pos = used.reshape(T, K).to(torch.int32)
    a = torch.rand(T, K, generator=g).to(DEV)
    dY = torch.randn(T, H, generator=g).to(DEV).to(torch.bfloat16)

    for fn in (combine_backward_autograd, combine_backward_closed_form):
        dZp, _ = fn(Zp, pos, a, dY)
        mask = torch.ones(tk_pad, dtype=torch.bool, device=DEV)
        mask[used.long()] = False
        assert (dZp[mask] == 0).all(), f"{fn.__name__}: 未被引用的行被写脏值"

def test_duplicate_pos_accumulates():
    """pos有重复相加而非覆盖"""
    T, K, H = 2, 2, 4
    g = torch.Generator().manual_seed(5)
    Zp = torch.randn(8, H, generator=g).to(DEV).to(torch.bfloat16)
    pos = torch.tensor([[0, 0], [1, 2]], device=DEV, dtype=torch.int32)
    a = torch.rand(T, K, generator=g).to(DEV)
    dY = torch.randn(T, H, generator=g).to(DEV).to(torch.bfloat16)

    dY64 = dY.to(torch.float64)
    expect0 = (a[0, 0].item() + a[0, 1].item()) * dY64[0]

    for fn in (combine_backward_autograd, combine_backward_closed_form):
        dZp, _ = fn(Zp, pos, a, dY)
        err = (dZp[0].to(torch.float64) - expect0).abs().max().item()
        bound = ((2 * EPS32 + _eps_out(dZp.dtype)) * 4.0
                 * (abs(a[0, 0].item()) + abs(a[0, 1].item()))
                 * dY64[0].abs().max().item())
        assert err <= bound, f"{fn.__name__}: row0累加错误 err={err:.3e} bound={bound:.3e}"

def _kb():
    return pytest.importorskip("ops.triton.combine_backward",
                               reason="waiting for ops/triton/combine_backward.py")

@pytest.mark.parametrize("T,K,H", [(1, 2, 3), (37, 5, 2047), (256, 8, 128)],
                         ids=["T1K2H3", "T37K5H2047", "T256K8H128"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32],
                         ids=lambda d: f"dtype{d}")
def test_kernel_matches_autograd(T, K, H, dtype):
    """kernel测试"""
    kb = _kb()
    Zp, pos, a, dY = make(T, K, H, dtype=dtype, seed=11)
    dZp_r, da_r = combine_backward_autograd(Zp, pos, a, dY)
    dZp_k, da_k = kb.combine_backward(Zp, pos, a, dY)

    assert dZp_k.shape == Zp.shape, f"dZp shape {tuple(dZp_k.shape)}"
    assert dZp_k.dtype == Zp.dtype, f"dZp dtype {dZp_k.dtype} != {Zp.dtype}"
    assert da_k.shape == a.shape, f"da shape {tuple(da_k.shape)}"
    assert da_k.dtype == a.dtype, f"da dtype {da_k.dtype} != {a.dtype}"

    b_da, b_dzp = grad_bounds(Zp, pos, a, dY, da_k, dZp_k)
    e_da = (da_k.to(torch.float64) - da_r.to(torch.float64)).abs()
    e_dzp = (dZp_k.to(torch.float64) - dZp_r.to(torch.float64)).abs()
    assert (e_da <= b_da).all(), f"da 超界 max_ratio={_max_ratio(e_da, b_da):.3f}"
    assert (e_dzp <= b_dzp).all(), f"dZp 超界 max_ratio={_max_ratio(e_dzp, b_dzp):.3f}"

def test_kernel_repeat_bitwise():
    """重复稳定性检验"""
    kb = _kb()
    Zp, pos, a, dY = make(64, 8, 256, dtype=torch.bfloat16, seed=13)
    d1, a1 = kb.combine_backward(Zp, pos, a, dY)
    for _ in range(5):
        d2, a2 = kb.combine_backward(Zp, pos, a, dY)
        assert torch.equal(d1, d2), "dZp 重复运行位级不稳定"
        assert torch.equal(a1, a2), "da 重复运行位级不稳定"

def test_kernel_needs_da_false_keeps_dzp():
    """need_da=False 省掉 Zp 的读, 但 dZp 必须与 need_da=True 位级相等."""
    kb = _kb()
    Zp, pos, a, dY = make(64, 8, 256, dtype=torch.bfloat16, seed=17)
    d_all, _ = kb.combine_backward(Zp, pos, a, dY, need_da=True)
    d_only, da_none = kb.combine_backward(Zp, pos, a, dY, need_da=False)
    assert da_none is None, "need_da=False 时 da 必须返回 None"
    assert torch.equal(d_all, d_only), "needs_da 改变了 dZp 的位模式"

def test_kernel_no_atomic():
    """dZp 靠 pos 双射保证无写冲突, 不得用原子累加."""
    import inspect

    kb = _kb()
    assert "atomic" not in inspect.getsource(kb), "backward kernel 不允许原子累加"

def test_kernel_need_dzp_false_returns_none(monkeypatch):
    """need_dzp=False: 返回 None, 且不分配 [tk_pad, H] 的 dZp 缓冲."""
    kb = _kb()
    Zp, pos, a, dY = make(64, 8, 256, dtype=torch.bfloat16, seed=41)

    dzp_allocs = []
    real_zeros, real_empty = torch.zeros, torch.empty

    def spy_zeros(*args, **kwargs):
        out = real_zeros(*args, **kwargs)
        if tuple(out.shape) == tuple(Zp.shape):
            dzp_allocs.append("zeros")
        return out

    def spy_empty(*args, **kwargs):
        out = real_empty(*args, **kwargs)
        if tuple(out.shape) == tuple(Zp.shape):
            dzp_allocs.append("empty")
        return out

    monkeypatch.setattr(torch, "zeros", spy_zeros)
    monkeypatch.setattr(torch, "empty", spy_empty)

    dZp, da = kb.combine_backward(Zp, pos, a, dY, need_dzp=False)

    assert dZp is None, "need_dzp=False 时 dZp 必须为 None"
    assert not dzp_allocs, f"need_dzp=False 时不应分配 dZp 缓冲: {dzp_allocs}"

    _, da_r = combine_backward_autograd(Zp, pos, a, dY)
    b_da, _ = grad_bounds(Zp, pos, a, dY, da, dY)
    e = (da.to(torch.float64) - da_r.to(torch.float64)).abs()
    assert (e <= b_da).all(), f"关掉 dZp 不该影响 da, max_ratio={_max_ratio(e, b_da):.3f}"


@pytest.mark.parametrize("need_dzp,need_da", [(True, True), (True, False), (False, True)],
                         ids=["dzp+da", "onlyDzp", "onlyDa"])
def test_kernel_switches_bitwise_consistent(need_dzp, need_da):
    """开关只决定"算不算", 不得改变已算出的那部分位模式."""
    kb = _kb()
    Zp, pos, a, dY = make(64, 8, 256, dtype=torch.bfloat16, seed=43)
    d_ref, da_ref = kb.combine_backward(Zp, pos, a, dY, need_dzp=True, need_da=True)
    d, da = kb.combine_backward(Zp, pos, a, dY, need_dzp=need_dzp, need_da=need_da)

    if need_dzp:
        assert torch.equal(d, d_ref), "开关改变了 dZp 的位模式"
    else:
        assert d is None
    if need_da:
        assert torch.equal(da, da_ref), "开关改变了 da 的位模式"
    else:
        assert da is None


def test_kernel_both_false_raises():
    """两个开关都关 = 调用方 bug, 必须显式拒绝."""
    kb = _kb()
    Zp, pos, a, dY = make(16, 4, 64, dtype=torch.bfloat16, seed=45)
    with pytest.raises(ValueError):
        kb.combine_backward(Zp, pos, a, dY, need_dzp=False, need_da=False)


def test_kernel_need_da_false_empty_zp_tk_pad_contract():
    """need_da=False 且传 1D empty(0) 占位 Zp 时: 漏传 tk_pad 必须报错; 显式传 tk_pad 须与全量位级相等."""
    kb = _kb()
    Zp, pos, a, dY = make(32, 4, 128, dtype=torch.bfloat16, seed=47)
    empty_zp = torch.empty(0, dtype=Zp.dtype, device=Zp.device)

    with pytest.raises(ValueError):
        kb.combine_backward(empty_zp, pos, a, dY, need_da=False)

    d_ref, _ = kb.combine_backward(Zp, pos, a, dY, need_da=True, need_dzp=True)
    d_only, da = kb.combine_backward(
        empty_zp, pos, a, dY, tk_pad=Zp.shape[0], need_da=False, need_dzp=True
    )
    assert da is None
    assert d_only.shape == Zp.shape and d_only.dtype == Zp.dtype
    assert torch.equal(d_only, d_ref), "空占位 Zp + 显式 tk_pad 的 dZp 应与全量位级相等"


def test_kernel_untouched_rows_stay_zero():
    """kernel 在存在 padding 行且 full_cover=False 时, 未被 pos 引用的行必须保持 0."""
    kb = _kb()
    T, K, H = 16, 4, 64
    tk_pad = T * K + 19
    g = torch.Generator().manual_seed(49)
    Zp = torch.randn(tk_pad, H, generator=g).to(DEV).to(torch.bfloat16)
    used = torch.randperm(tk_pad, generator=g)[: T * K]
    pos = used.reshape(T, K).to(DEV).to(torch.int32)
    a = torch.randn(T, K, generator=g).to(DEV).to(torch.float32)
    dY = torch.randn(T, H, generator=g).to(DEV).to(torch.bfloat16)

    dZp, _ = kb.combine_backward(Zp, pos, a, dY, full_cover=False)
    mask = torch.ones(tk_pad, dtype=torch.bool, device=DEV)
    mask[used.to(DEV).long()] = False
    assert (dZp[mask] == 0).all(), "kernel 未被引用的 padding 行存在脏值"


def test_kernel_empty_tokens():
    """T=0 边界: need_da=True/False 都应返回正确形状与 dtype 的全零张量."""
    kb = _kb()
    K, H, tk_pad = 4, 64, 16
    Zp = torch.randn(tk_pad, H, device=DEV, dtype=torch.bfloat16)
    pos = torch.empty((0, K), device=DEV, dtype=torch.int32)
    a = torch.empty((0, K), device=DEV, dtype=torch.float32)
    dY = torch.empty((0, H), device=DEV, dtype=torch.bfloat16)

    dZp, da = kb.combine_backward(Zp, pos, a, dY, need_da=True, need_dzp=True)
    assert dZp.shape == (tk_pad, H) and dZp.dtype == torch.bfloat16 and (dZp == 0).all()
    assert da.shape == (0, K) and da.dtype == torch.float32

    empty_zp = torch.empty(0, device=DEV, dtype=torch.bfloat16)
    dZp2, da2 = kb.combine_backward(
        empty_zp, pos, a, dY, tk_pad=tk_pad, need_da=False, need_dzp=True
    )
    assert da2 is None
    assert dZp2.shape == (tk_pad, H) and dZp2.dtype == torch.bfloat16 and (dZp2 == 0).all()
