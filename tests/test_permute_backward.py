"""
W5: permute backward 的判据.

分工:
  - 手算小例: 肉眼核对公式与 padding 跳过语义
  - 独立 PyTorch autograd 参考(只用前向 perm 建图, 不共用 pos 逻辑) + float64 oracle 对账
  - padding 填 NaN: 证未引用物理行完全不被读取
  - 重复性与 BLOCK/warp 位级不变性: 证归约被关在单 program 内且严格按 j 升序
  - 静态无原子检查 + 空输入/预分配缓冲边界

容差口径(承 W4/W5): (K·eps32 + eps_out)·Σ|项|·4, 禁止逐元素 rtol.
"""
import inspect

import pytest
import torch

from ops.triton.permute_backward import permute_backward
from tests.test_combine_backward import _eps_out, _kb, _max_ratio, EPS32, SAFETY
from reference.permute_backward import permute_backward_autograd, permute_backward_oracle

DEV = torch.device("cuda")
SHAPES = [(1, 2, 3), (37, 5, 2047), (256, 8, 128)]
SHAPE_IDS = ["T1K2H3", "T37K5H2047", "T256K8H128"]
DTYPES = [torch.bfloat16, torch.float32]
DTYPE_IDS = ["bf16", "fp32"]

def make_case(T: int, K: int, H: int, extra_pad: int = 13,
              dtype: torch.dtype = torch.bfloat16, seed: int = 0):
    """构造满足 W3 契约(perm[pos[t,j]] == t*K+j, padding 填 T*K)的随机样例"""
    g = torch.Generator().manual_seed(seed)
    tk_pad = T * K + extra_pad
    used = torch.randperm(tk_pad, generator=g)[: T * K]
    pos = used.reshape(T, K).to(DEV, dtype=torch.int32)

    perm = torch.full((tk_pad,), T * K, dtype=torch.int32)
    perm[used] = torch.arange(T * K, dtype=torch.int32)
    perm = perm.to(DEV)

    dXp = torch.randn(tk_pad, H, generator=g).to(DEV, dtype=dtype)
    return dXp, perm, pos

def permute_grad_bound(dXp, pos, out_dtype):
    """K步累加+最终cast条件化误差上界"""
    K = pos.shape[1]
    s = dXp[pos.long()].to(torch.float64).abs().sum(dim=1)
    return (K * EPS32 + _eps_out(out_dtype)) * s * SAFETY

def test_hand_case_exact():
    """手算核对"""
    dXp = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [10.0, 20.0, 30.0],
            [100.0, 200.0, 300.0],
            [1000.0, 2000.0, 3000.0],
            [999.0, 999.0, 999.0],
        ],
        device=DEV,
        dtype=torch.float32,
    )
    pos = torch.tensor([[2, 0], [3, 1]], device=DEV, dtype=torch.int32)
    expect = torch.tensor(
        [
            [101.0, 202.0, 303.0],
            [1010.0, 2020.0, 3030.0],
        ],
        device=DEV,
        dtype=torch.float32,
    )

    got = permute_backward(dXp, pos)
    assert got.shape == expect.shape and got.dtype == expect.dtype
    assert torch.equal(got, expect), f"手算核对失败: got={got}"

@pytest.mark.parametrize("T,K,H", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_matches_autograd_and_oracle(T, K, H, dtype):
    """对照autograd和oracle方法"""
    dXp, perm, pos = make_case(T, K, H, extra_pad=13, dtype=dtype, seed=11)

    got = permute_backward(dXp, pos)
    assert got.shape == (T, H)
    assert got.dtype == dXp.dtype

    ref_auto = permute_backward_autograd(dXp, perm, T, K)
    ref_f64 = permute_backward_oracle(dXp, pos)
    bound = permute_grad_bound(dXp, pos, got.dtype)

    e_auto = (got.to(torch.float64) - ref_auto.to(torch.float64)).abs()
    e_f64 = (got.to(torch.float64) - ref_f64).abs()
    assert (e_auto <= bound).all(), f"vs autograd 超界 max_ratio={_max_ratio(e_auto, bound):.3f}"
    assert (e_f64 <= bound).all(), f"vs oracle 超界 max_ratio={_max_ratio(e_f64, bound):.3f}"

def test_padding_nan_does_not_leak():
    """padding 行全部填 NaN 时, 输出不得出现 NaN 且应与填 0 时位级相等"""
    dXp_zero, perm, pos = make_case(64, 5, 256, extra_pad=21, dtype=torch.bfloat16, seed=17)
    valid = perm < 64 * 5
    dXp_zero[~valid] = 0.0

    dXp_nan = dXp_zero.clone()
    dXp_nan[~valid] = float("nan")

    out_zero = permute_backward(dXp_zero, pos)
    out_nan = permute_backward(dXp_nan, pos)
    assert not torch.isnan(out_nan).any(), "padding 行的 NaN 污染了 dX"
    assert torch.equal(out_zero, out_nan), "padding 行内容不应影响有效 token 的位模式"

def test_repeat_and_block_invariance():
    """重复稳定性输出检验"""
    dXp, _, pos = make_case(64, 8, 256, extra_pad=17, dtype=torch.bfloat16, seed=23)
    base = permute_backward(dXp, pos)

    for _ in range(5):
        again = permute_backward(dXp, pos)
        assert torch.equal(base, again), "重复运行输出位级不稳定"
    for bt, bh, nw in [(4, 64, 2), (8, 128, 4), (16, 256, 8)]:
        alt = permute_backward(dXp, pos, block_t=bt, block_h=bh, num_warps=nw)
        assert torch.equal(base, alt), f"配置({bt}, {bh}, {nw})改变了位模式"

def test_no_atomic():
    """按照K归约但不能出现原子操作"""
    import ops.triton.permute_backward as pb

    assert "atomic" not in inspect.getsource(pb), "permute不允许原子累加"

def test_empty_tokens():
    """T=0 边界应返回 (0, H) 同 dtype/device 的空张量"""
    dXp = torch.randn(8, 64, device=DEV, dtype=torch.bfloat16)
    pos = torch.empty((0, 4), device=DEV, dtype=torch.int32)
    out = permute_backward(dXp, pos)
    assert out.shape == (0, 64) and out.dtype == torch.bfloat16 and out.device == dXp.device

def test_preallocated_dx():
    """检查预分配"""
    dXp, _, pos = make_case(32, 4, 128, extra_pad=9, dtype=torch.bfloat16, seed=29)
    ref = permute_backward(dXp, pos)

    buf = torch.full((32, 128), -1.0, device=DEV, dtype=torch.bfloat16)
    out = permute_backward(dXp, pos, dX=buf)
    assert out.data_ptr() == buf.data_ptr(), "应复用调用方传入的 dX 缓冲"
    assert torch.equal(out, ref), "预分配与自动分配结果不一致"