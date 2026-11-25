"""combine kernel 的判据测试.

分工:
  - 与 combine_gather 位级比较: 判"顺序与精度路径是否一致"
  - 与 combine_oracle 容差比较: 判"数值是否正确"
  - BLOCK 不变性: 判"归约是否被关在 program 内"

已知: fp32 下 kernel 与 gather 差几 ulp(源码被合成FMA), bf16 输出会被舍入抹平;
      阈值见 docs/determinism.md 15.3 与 15.6.
"""
import torch
import pytest

from ops.triton.combine import combine_tokens, combine_tokens_v2
from reference.combine_det import combine_gather, combine_oracle, combine_scatter

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="need cuda")

DEV = torch.device("cuda")
ATOL = {torch.float32: 1e-5, torch.bfloat16: 2e-2, torch.float16: 2e-2}
RTOL = {torch.float32: 1e-6, torch.bfloat16: 2e-2}
FMA_ATOL = 1e-6

def _cond_bound(Zp, pos, a, K, out_dtype, margin=4.0):
    """K步累加 + 最终cast 的逐元素误差上界.

    每步误差 <= eps*|部分和| <= eps*Σ|项|, 累加 K 步;
    最终 cast 再加 <= eps_out*|v| <= eps_out*Σ|项|.
    用 Σ|项| 而不是 |Σ|: 后者在发生抵消的元素上趋近 0, 界会跟着失效.
    实测 8 组配置 max_ratio <= 0.99, margin 取 4 倍.
    """
    z_abs = Zp[pos.long()].abs().to(torch.float64)
    terms = a.abs().to(torch.float64)[:, :, None] * z_abs
    s = terms.sum(dim=1)                                    # [T,H] Σ|项|
    eps32 = 2.0 ** -24                                      # kernel与gather都按fp32累加
    eps_out = 2.0 ** -24 if out_dtype is torch.float32 else 2.0 ** -8
    return (K * eps32 + eps_out) * s * margin

def make(T, K, H, tk_pad=None, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    tk_pad = tk_pad if tk_pad is not None else T * K
    Zp = torch.randn(tk_pad, H, generator=g).to(dtype).to(DEV)
    pos = torch.randint(0, tk_pad, (T, K), generator=g).to(DEV).to(torch.int32)
    a = torch.rand(T, K, generator=g).to(dtype).to(DEV)
    return Zp, pos, a

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_vs_gather(dtype):
    """bf16/fp16 期望位级相等; fp32 允许 FMA 造成的 ulp 级差异."""
    Zp, pos, a = make(64, 4, 128, dtype=dtype, seed=1)
    got = combine_tokens(Zp, pos, a)
    ref = combine_gather(Zp, pos, a)

    assert got.dtype == Zp.dtype and got.shape == (64, 128)
    if dtype == torch.float32:
        diff = (got - ref).abs().max().item()
        assert diff <= FMA_ATOL, f"fp32与gather差{diff:.3e}, 超过容差"
    else:
        assert torch.equal(got, ref), f"{dtype}和gather不位级相等"

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=lambda d: str(d))
def test_vs_oracle(dtype):
    Zp, pos, a = make(128, 4, 256, dtype=dtype, seed=2)
    got = combine_tokens(Zp, pos, a)
    orc = combine_oracle(Zp, pos, a)
    diff = (got.to(torch.float) - orc).abs().max().item()
    assert diff <= ATOL[dtype], f"{dtype}与oracle差{diff:.3e}，阈值{ATOL[dtype]}"

def test_block_invariance():
    """BLOCK改变不能改变输出不变性"""
    Zp, pos, a = make(200, 4, 300, dtype=torch.float32, seed=3)
    base = combine_tokens(Zp, pos, a, block_t=16, block_h=32)
    for bt, bh in ((1, 32), (32, 64), (64, 256)):
        cur = combine_tokens(Zp, pos, a, block_t=bt, block_h=bh)
        assert torch.equal(cur, base), f"block={bt}, block_h={bh}, 输出不稳定"

def test_repeat_stability():
    Zp, pos, a = make(128, 8, 256, dtype=torch.bfloat16, seed=4)
    base = combine_tokens(Zp, pos, a)
    for _ in range(10):
        assert torch.equal(combine_tokens(Zp, pos, a), base), "重复运行输出不稳定"

def test_row_permutation():
    """打乱token行按原顺序还原输出应该相等"""
    Zp, pos, a = make(96, 4, 64, dtype=torch.float32, seed=5)
    base = combine_tokens(Zp, pos, a)
    # generator默认在cpu上
    # RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'
    order = torch.randperm(96, generator=torch.Generator().manual_seed(0)).to(DEV)
    cur = combine_tokens(Zp, pos[order], a[order])
    assert torch.equal(cur, base[order]), "token行序改变了结果"

def test_batch_companion():
    """前面拼接无关token，目标行输出应不变"""
    Zp, pos, a = make(64, 4, 64, dtype=torch.bfloat16, seed=6)
    base = combine_tokens(Zp, pos, a)

    extra = 37
    Zp2, pos2, a2 = make(64 + extra, 4, 64, dtype=torch.bfloat16, seed=6)
    pos_cat = torch.cat([pos2[:extra], pos], dim=0)
    a_cat = torch.cat([a2[:extra], a], dim=0)
    cur = combine_tokens(Zp2, pos_cat, a_cat)
    assert torch.equal(cur[extra:], base), "同batchtokens影响了结果稳定性"

@pytest.mark.parametrize(
    "T, K, H, tk_pad",
    [(1, 1, 1, 1), (1, 4, 7, 4), (37, 3, 2047, 111), (1000, 8, 33, 8000)],
    ids=lambda x: str(x),
)
def test_shapes(T, K, H, tk_pad):
    Zp, pos, a = make(T, K, H, tk_pad=tk_pad, dtype=torch.float32, seed=7)
    got = combine_tokens(Zp, pos, a)
    orc = combine_oracle(Zp, pos, a)
    assert got.shape == (T, H)
    assert (got.to(torch.float64) - orc).abs().max().item() <= ATOL[torch.float32]

def test_zero_weights():
    Zp, pos, a = make(32, 4, 32, dtype=torch.float32, seed=8)
    a = torch.zeros_like(a)
    got = combine_tokens(Zp, pos, a)
    assert torch.equal(got, torch.zeros_like(got)), "weights全0结果应该也是全0"

def test_no_atomic_no_sum():
    """不得出现原子操作，不得对k维度进行树形归约"""
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "ops" / "triton" / "combine.py"
    text = src.read_text(encoding="utf-8")
    assert "atomic" not in text, "kernel不能出现原子操作"
    assert "tl.sum" not in text, "不允许对k维做树形规约"

def test_fp32_weights_bf16_output():
    """真实MoE专家输出bf16，router权重fp32 当前基准将weights转成了bf16
    Zp: bf16, a: float32, pos: int32"""
    Zp, pos, a = make(64, 4, 128, dtype=torch.float32, seed=1)
    Zp = Zp.to(torch.bfloat16)

    got = combine_tokens(Zp, pos, a)
    assert got.dtype == Zp.dtype
    assert a.dtype == torch.float32
    orc = combine_oracle(Zp, pos, a)
    diff = (got.to(torch.float) - orc).abs().max().item()
    assert diff <= 2e-2, f"{torch.bfloat16}与oracle差{diff:.3e}，阈值{2e-2}"

    for _ in range(5):
        assert torch.equal(combine_tokens(Zp, pos, a), got), "重复运行输出不稳定"

@pytest.mark.parametrize("K", [3, 8], ids=lambda k: f"K{k}")
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32], 
                         ids=lambda d: f"dtype{d}")
def test_rounding_sensitive_k(K, out_dtype):
    T, H = 128, 256
    tk_pad = T * K
    Zp, pos, a = make(T, K, H, tk_pad)
    Zp = Zp.to(out_dtype)
    a = 10 ** torch.randn(T, K, generator=torch.Generator().manual_seed(7)).to(DEV)

    got = combine_tokens(Zp, pos, a)
    ref = combine_gather(Zp, pos, a) # 同精度路径 只差FMA计算
    orc = combine_oracle(Zp, pos, a) # 精确参考 差K次舍入误差

    for _ in range(5):
        assert torch.equal(combine_tokens(Zp, pos, a), got), "重复运行位级不稳定"

    # 两条比较都用同一个 cond 加权界: 用 |Σ| 作分母时, 抵消元素会失效
    bound = _cond_bound(Zp, pos, a, K, out_dtype)

    diff_o = (got.to(torch.float64) - orc).abs()
    assert (diff_o <= bound).all(), (
        f"vs oracle 超过cond加权界: max_ratio={(diff_o / bound).max():.2f}, K={K}")

    diff_g = (got.to(torch.float64) - ref.to(torch.float64)).abs()
    assert (diff_g <= bound).all(), (
        f"vs gather 超过cond加权界: max_ratio={(diff_g / bound).max():.2f}, K={K}")


# ---------------------------------------------------------------- v2: 预取版
VARIANTS = {"v1": combine_tokens, "v2": combine_tokens_v2}


@pytest.mark.parametrize("K", [2, 3, 8], ids=lambda k: f"K{k}")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=lambda d: f"dtype{d}")
@pytest.mark.parametrize("T,H", [(1, 3), (37, 2047), (256, 128)],
                         ids=["T1H3", "T37H2047", "T256H128"])
def test_v2_matches_v1_bitwise(K, dtype, T, H):
    """v2 只把 pos/a 的加载提前, 累加顺序不变, 必须与 v1 位级相等.

    覆盖: K 非 2 的幂(走 BLOCK_K 的 pad+mask), H 非 2 的幂, T=1 的边界.
    """
    Zp, pos, a = make(T, K, H, dtype=dtype, seed=21)
    v1 = combine_tokens(Zp, pos, a, check_pos=False)
    v2 = combine_tokens_v2(Zp, pos, a, check_pos=False)

    assert v2.shape == v1.shape, f"shape {v2.shape} != {v1.shape}"
    assert v2.dtype == v1.dtype, f"dtype {v2.dtype} != {v1.dtype}"
    assert torch.equal(v2, v1), f"v2 与 v1 不位级相等: K={K} T={T} H={H} {dtype}"


@pytest.mark.parametrize("K", [2, 3, 8], ids=lambda k: f"K{k}")
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16],
                         ids=lambda d: f"out{d}")
@pytest.mark.parametrize("T,H", [(1, 3), (37, 2047), (256, 128)],
                         ids=["T1H3", "T37H2047", "T256H128"])
def test_v2_matches_v1_mixed_dtype(K, out_dtype, T, H):
    """真实配置: 专家输出 bf16/fp16, 路由权重 fp32.

    make() 把 a 和 Zp 绑成同一 dtype, 所以上面那条位级测试覆盖不到混合 dtype;
    而 a 的 dtype 会改变 a_ptr 的 element_ty, 是重新编译的 specialization.
    """
    Zp, pos, a = make(T, K, H, dtype=torch.float32, seed=41)
    Zp = Zp.to(out_dtype)
    assert a.dtype == torch.float32, f"a 应为 fp32, 实际 {a.dtype}"

    v1 = combine_tokens(Zp, pos, a, check_pos=False)
    v2 = combine_tokens_v2(Zp, pos, a, check_pos=False)

    assert v1.dtype == out_dtype and v2.dtype == out_dtype
    assert torch.equal(v2, v1), (
        f"混合 dtype 下 v2 与 v1 不位级相等: K={K} out={out_dtype} "
        f"T={T} H={H} max_diff={(v2.float() - v1.float()).abs().max().item():.3e}")


@pytest.mark.parametrize("name", ["v1", "v2"], ids=lambda s: s)
@pytest.mark.parametrize("w", [1, 2, 8], ids=lambda w: f"w{w}")
def test_num_warps_invariance(name, w):
    """num_warps 只改线程划分, 两个版本都不应改变位模式."""
    fn = VARIANTS[name]
    Zp, pos, a = make(200, 4, 256, dtype=torch.float32, seed=31)

    base = fn(Zp, pos, a, block_t=16, block_h=128, num_warps=4, check_pos=False)
    cur = fn(Zp, pos, a, block_t=16, block_h=128, num_warps=w, check_pos=False)
    assert torch.equal(cur, base), f"{name}: num_warps={w} 改变了位模式"
