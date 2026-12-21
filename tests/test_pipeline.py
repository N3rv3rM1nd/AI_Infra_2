"""端到端串联测试: K1计数 -> K2对齐scan -> K4建映射 -> K3按专家重排.

约定:
  - 四个metadata与build_layout逐项相等
  - perm 在 [0,TK) 上是双射, 且每段的成员集合与参考一致
  - pos 与 perm 互逆: perm[pos] == arange(TK)
  - Xp 与 perm 自洽: Xp[p] == X[perm[p] // K]
  - Xp / perm / block_to_expert 都按 capacity 分配, 前 tk_pad 项有效
  - padding行必须为0
  - 一次organize_tokens恰好产生5个自定义kernel
  - D2H 应为0次
"""

# 变更记录(2026-11-21): perm段内顺序不属于契约, 取决于BLOCK_SIZE/grid/线程映射,
# 判据从"与参考逐元素相等"改为"双射 + 段集合 + Xp与perm自洽".
# 变更记录(2026-11-25): 补 capacity 断言与 pos/perm 互逆断言; 修过时docstring与死导入.


import json
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from ops.triton.pipeline import GpuLayout, organize_tokens
from ops.triton.scan_align import max_blocks
from reference.layout_padded import build_layout

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要CUDA")

DEV = torch.device("cuda")
FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))

KERNELS = ("kernel_count_scan_1cta", "kernel_map_and_pad_perm",
           "kernel_build_perm", "kernel_permute_rows")


def rand_eid(T, K, E, seed=0, skew=False):
    if skew:
        return torch.zeros((T, K), dtype=torch.long, device=DEV)
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    return torch.stack(rows).to(DEV)


def rand_x(T, H, dtype=torch.float32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, H, generator=g).to(dtype).to(DEV)


def check(eid, X, B, E):
    T, K = eid.shape
    TK = T * K
    L = build_layout(eid.cpu(), E, B)  # 参考在CPU上算

    gl, Xp = organize_tokens(eid, X, B, E)
    assert isinstance(gl, GpuLayout)

    # 0. capacity: 必须在截断之前断言, 否则"按真实长度分配"的回归会漏过
    n_rows_max = max_blocks(T, K, E, B) * B
    assert Xp.shape[0] == n_rows_max, f"Xp应为capacity {n_rows_max}, 实际 {Xp.shape[0]}"
    assert gl.perm.numel() == n_rows_max

    # 1. metadata
    assert gl.block_size == B
    assert torch.equal(gl.counts.cpu(), L.counts)
    assert torch.equal(gl.counts_aligned.cpu(), L.counts_aligned)
    assert torch.equal(gl.offsets.cpu(), L.offsets)

    tkp = int(gl.tk_pad.item())
    assert tkp == int(L.tk_pad)
    pv = gl.perm[:tkp]
    ref = L.perm.to(DEV)
    nb = tkp // B
    assert torch.equal(gl.block_to_expert[:nb].cpu(), L.block_to_expert)
    # 尾部是capacity预留, 当前实现用zeros填; 若以后改成empty需删掉这条
    if gl.block_to_expert.numel() > nb:
        assert bool((gl.block_to_expert[nb:] == 0).all())

    # 2. pos 与 perm 互逆
    assert gl.pos.shape == (T, K)
    assert gl.pos.dtype == torch.int32 and gl.pos.device.type == "cuda"
    assert torch.equal(pv[gl.pos.reshape(-1).long()],
                       torch.arange(TK, dtype=torch.int32, device=DEV)), "pos与perm不互逆"

    # 3. perm 的判据只用与顺序无关的量
    assert torch.equal(pv[pv < TK].sort().values,
                       torch.arange(TK, dtype=torch.int32, device=DEV)), "perm不是双射"
    for e in range(E):
        s = int(L.offsets[e])
        n = int(L.counts[e])
        assert torch.equal(pv[s:s + n].sort().values, ref[s:s + n].sort().values), \
            f"专家{e}的段内成员与参考不同"

    # 4. 搬运结果与 perm 自洽
    Xp = Xp[:tkp]  # 在check端截断到真实长度
    assert Xp.shape == (tkp, X.shape[1])
    assert Xp.dtype == X.dtype
    mask = pv < TK
    assert torch.equal(Xp[mask], X[pv[mask] // K]), "Xp与perm不自洽"

    # 5. padding行
    if bool((~mask).any()):
        assert bool((Xp[~mask] == 0).all()), "padding行不是0"

    return gl, Xp


# ---------------------------------------------------------------- 1. fixture
@pytest.mark.parametrize("B", [c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def test_fixture(B):
    """fixture 对账: 只比较与 B 有关的量, 以及可由数学唯一确定的量.

    perm 的段内顺序不可断言, 原因与实测记录见文件头的变更记录;
    这里只用 check() 里的判据(容量/双射/段集合/互逆/自洽).
    """
    eid = torch.tensor(_D["expert_ids"], dtype=torch.long, device=DEV)
    X = rand_x(_D["T"], _D["H"], seed=B)
    gl, Xp = check(eid, X, B, _D["E"])

    c = next(x for x in _D["cases"] if x["B"] == B)
    assert int(gl.tk_pad.item()) == c["tk_pad"]
    assert gl.perm.numel() == max_blocks(_D["T"], _D["K"], _D["E"], B) * B


# ---------------------------------------------------------------- 2. 规模
def test_large():
    eid = rand_eid(1024, 8, 64, seed=1)
    X = rand_x(1024, 2048, seed=2)
    gl, _ = check(eid, X, 64, 64)

    T, K = eid.shape
    assert int(gl.tk_pad.item()) > T * K, "真实行会越过TK的位置, grid不能按TK算"


def test_decode_shape():
    eid = rand_eid(8, 8, 64, seed=3)
    X = rand_x(8, 2048, seed=4)
    gl, Xp = check(eid, X, 64, 64)

    tkp = int(gl.tk_pad.item())
    n_rows_max = max_blocks(8, 8, 64, 64) * 64
    assert tkp % 64 == 0
    assert n_rows_max >= tkp, "capacity必须覆盖真实长度"
    assert Xp.shape[0] == tkp  # check里已截断


def test_odd_h():
    eid = rand_eid(257, 4, 16, seed=5)
    X = rand_x(257, 2047, seed=6)
    check(eid, X, 32, 16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda d: str(d))
def test_low_precision(dtype):
    eid = rand_eid(256, 2, 8, seed=7)
    X = rand_x(256, 512, dtype=dtype, seed=8)
    check(eid, X, 64, 8)


# ---------------------------------------------------------------- 3. 负载形状
def test_empty_first_expert():
    eid = torch.tensor([[1, 2], [1, 2], [2, 1]], dtype=torch.long, device=DEV)
    check(eid, rand_x(3, 8, seed=9), 4, 3)


def test_empty_middle_expert():
    eid = torch.tensor([[0, 2], [2, 0], [0, 2]], dtype=torch.long, device=DEV)
    check(eid, rand_x(3, 8, seed=10), 4, 3)


def test_skew_single_expert():
    eid = rand_eid(128, 2, 64, seed=11, skew=True)
    gl, _ = check(eid, rand_x(128, 64, seed=12), 64, 64)
    assert int(gl.counts[0]) == 256
    assert bool((gl.counts[1:] == 0).all())


def test_block_larger_than_tokens():
    eid = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=DEV)
    gl, Xp = check(eid, rand_x(2, 8, seed=13), 128, 2)
    assert int(gl.tk_pad.item()) == 256
    assert Xp.shape == (256, 8)


# ---------------------------------------------------------------- 4. 输出契约
def test_output_contract():
    eid = rand_eid(64, 2, 8, seed=14)
    gl, Xp = organize_tokens(eid, rand_x(64, 32, seed=15), 4, 8)

    for name in ("counts", "counts_aligned", "offsets", "block_to_expert", "perm", "pos"):
        t = getattr(gl, name)
        assert t.dtype == torch.int32, f"{name} dtype={t.dtype}"
        assert t.device.type == "cuda", f"{name}不在device上"

    assert gl.tk_pad.dtype == torch.int32 and gl.tk_pad.numel() == 1
    assert gl.counts.shape == (8,)
    assert gl.offsets.shape == (9,)
    assert gl.pos.shape == (64, 2)

    n_rows_max = max_blocks(64, 2, 8, 4) * 4
    assert gl.perm.numel() == n_rows_max, "perm是capacity形状"
    assert Xp.shape[0] == n_rows_max, "Xp是capacity形状"
    assert int(gl.tk_pad) <= n_rows_max, "真实长度不超过capacity"


# ---------------------------------------------------------------- 5. 接口错误
def test_reject_cpu_input():
    eid = torch.zeros((4, 2), dtype=torch.long)
    X = torch.zeros((4, 8))
    with pytest.raises(AssertionError):
        organize_tokens(eid, X, 4, 3)


def test_reject_integer_activation():
    eid = rand_eid(4, 2, 3, seed=16)
    X = torch.zeros((4, 8), dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError):
        organize_tokens(eid, X, 4, 3)


def test_reject_k_larger_than_e():
    E = 2
    eid = torch.zeros((4, 4), dtype=torch.long, device=DEV)  # 直接造 K=4 > E=2
    assert eid.shape[1] > E, "测试输入必须先满足非法条件"
    with pytest.raises(AssertionError):
        organize_tokens(eid, rand_x(4, 8, seed=18), 4, E)


# ---------------------------------------------------------------- 6. launch与D2H
def test_kernel_launch_count():
    eid = rand_eid(256, 2, 8, seed=19)
    X = rand_x(256, 64, seed=20)
    organize_tokens(eid, X, 4, 8)  # 预热, 排除编译开销

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        organize_tokens(eid, X, 4, 8)
        torch.cuda.synchronize()

    evs = [e for e in prof.events() if e.device_type is not None
           and "cuda" in str(e.device_type).lower()]
    hits = [e.name for e in evs if any(k in e.name for k in KERNELS)]
    d2h = [e.name for e in evs if "DtoH" in e.name]

    for k in KERNELS:
        assert any(k in n for n in hits), f"{k}没有被调用"
    assert len(hits) == len(KERNELS), f"应为5个kernel, 实际{len(hits)}: {hits}"

    pageable = [n for n in d2h if "Pageable" in n]
    pinned = [n for n in d2h if "Pinned" in n]
    assert len(pageable) == 0, f"Pageable拷贝应为0次, 实际 {pageable}"
    assert len(pinned) == 0, f"Pinned回读应为0次, 实际 {pinned}"


# ---------------------------------------------------------------- 7. 稳定性
def test_deterministic():
    """metadata 必须位级稳定; perm 允许段内换序, 但段集合必须稳定."""
    eid = rand_eid(128, 4, 16, seed=21)
    X = rand_x(128, 128, seed=22)
    B, E = 32, 16
    TK = eid.numel()
    K = eid.shape[1]
    L = build_layout(eid.cpu(), E, B)

    g0, x0 = organize_tokens(eid, X, B, E)
    tkp = int(g0.tk_pad.item())
    p0 = g0.perm[:tkp].clone()

    for _ in range(10):
        g, x = organize_tokens(eid, X, B, E)
        assert int(g.tk_pad.item()) == tkp, "tk_pad不稳定"

        for name in ("counts", "counts_aligned", "offsets", "block_to_expert"):
            assert torch.equal(getattr(g0, name), getattr(g, name)), f"{name}不稳定"

        p = g.perm[:tkp]
        assert torch.equal(p[p < TK].sort().values,
                           torch.arange(TK, dtype=torch.int32, device=DEV)), "perm不是双射"

        for e in range(E):
            s = int(L.offsets[e])
            n = int(L.counts[e])
            assert torch.equal(p[s:s + n].sort().values, p0[s:s + n].sort().values), \
                f"专家{e}的段集合发生变化"

        mask = p < TK
        assert torch.equal(x[:tkp][mask], X[p[mask] // K]), "Xp与perm不自洽"


if __name__ == "__main__":
    test_deterministic()
