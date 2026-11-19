"""K2 scan_align 对账测试.

约定:
  - counts_aligned / offsets / block_to_expert 全部与参考位级相等
  - block_to_expert 只有前 tk_pad//B 项有效, 其余是上界预留且必须为0
  - tk_pad 是device上的int32张量, 全程不做D2H

期望来源约定: 数值快照只从fixture的cases按B取, 测试里不出现字面量数组;
结构性参考一律由build_layout按同一个B现算.
"""
'''
(ai-infra-2) (base) hejiarui@server25:~/AI_infra_2$ .venv/bin/python -m tests.test_triton_scan_align
T=8192 K=8 E=64 B=64 tk_pad=67456 | triton   80.21 us | torch  153.52 us
T=64 K=8 E=64 B=64 tk_pad=4096 | triton  108.38 us | torch  149.46 us
T=8192 K=8 E=64 B=128 tk_pad=69248 | triton   99.70 us | torch  152.70 us
'''

import json
from pathlib import Path

import pytest
import torch

from ops.triton.scan_align import max_blocks, scan_align
from reference.layout_padded import build_layout
from triton_cuda_test.triton_token_gather import do_bench
from tests.test_triton_count import rand_eid

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要 CUDA")

DEV = torch.device("cuda")
FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))


def case_of(B):
    """按B取fixture里的那一条, 避免把某一个B的数字抄死在测试里."""
    return next(c for c in _D["cases"] if c["B"] == B)


def run(eid, B, E):
    L = build_layout(eid.cpu(), E, B)
    counts = L.counts.to(DEV)
    ca, off, mp, tk = scan_align(counts, B, eid.shape[0], eid.shape[1])
    return ca, off, mp, tk, L


def assert_matches(ca, off, mp, tk, L, B):
    assert L.block_size == B, f"Layout的block_size={L.block_size}与传入的B={B}不一致"

    tkp = int(tk.item())
    nb = tkp // B

    assert torch.equal(ca.cpu(), L.counts_aligned), "counts_aligned不匹配"
    assert torch.equal(off.cpu(), L.offsets), "offsets不匹配"
    assert tkp == int(L.tk_pad), "tk_pad不匹配"
    assert torch.equal(mp[:nb].cpu(), L.block_to_expert), "block_to_expert不匹配"
    if mp.numel() > nb:
        assert bool((mp[nb:] == 0).all()), "上界预留区必须为0"


# ---------------------------------------------------------------- 1. fixture
@pytest.mark.parametrize("B", [c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def test_fixture(B):
    c = case_of(B)
    eid = torch.tensor(_D["expert_ids"], dtype=torch.long, device=DEV)
    ca, off, mp, tk, L = run(eid, B, _D["E"])

    # 数值快照随B变化, 一律从cases取
    assert torch.equal(ca.cpu(), torch.tensor(c["counts_aligned"], dtype=torch.int32))
    assert torch.equal(off.cpu(), torch.tensor(c["offsets"], dtype=torch.int32))
    assert int(tk.item()) == c["tk_pad"]
    assert torch.equal(mp[: len(c["block_to_expert"])].cpu(),
                       torch.tensor(c["block_to_expert"], dtype=torch.int32))

    assert_matches(ca, off, mp, tk, L, B)


# ---------------------------------------------------------------- 2. E不是2的幂
@pytest.mark.parametrize("E", [3, 5, 6, 7, 12, 100], ids=lambda e: f"E{e}")
def test_e_not_power_of_two(E):
    """BLOCK_E补齐的lane是0, 比较时必须带mask, 否则每条多算1."""
    eid = rand_eid(128, 2, E, seed=E)
    ca, off, mp, tk, L = run(eid, 4, E)
    assert_matches(ca, off, mp, tk, L, 4)


# ---------------------------------------------------------------- 3. 空专家位置
def test_empty_first_expert():
    """专家0没有任何token: offsets开头会出现重复值."""
    eid = torch.tensor([[1, 2], [1, 2], [2, 1]], dtype=torch.long, device=DEV)
    for B in (4, 2, 1):
        ca, off, mp, tk, L = run(eid, B, 3)
        assert int(L.counts[0]) == 0
        assert_matches(ca, off, mp, tk, L, B)


def test_empty_middle_expert():
    eid = torch.tensor([[0, 2], [2, 0], [0, 2]], dtype=torch.long, device=DEV)
    ca, off, mp, tk, L = run(eid, 4, 3)
    assert int(L.counts[1]) == 0
    assert_matches(ca, off, mp, tk, L, 4)


def test_all_but_one_expert_empty():
    eid = torch.full((16, 2), 7, dtype=torch.long, device=DEV)
    ca, off, mp, tk, L = run(eid, 4, 8)
    assert int(L.counts[7]) == 32
    assert_matches(ca, off, mp, tk, L, 4)


# ---------------------------------------------------------------- 4. block_size边界
@pytest.mark.parametrize("B", [1, 2, 64, 128], ids=lambda b: f"B{b}")
def test_block_size(B):
    eid = rand_eid(64, 2, 8, seed=B)
    ca, off, mp, tk, L = run(eid, B, 8)
    assert_matches(ca, off, mp, tk, L, B)


def test_block_larger_than_tokens():
    eid = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=DEV)
    ca, off, mp, tk, L = run(eid, 128, 2)
    assert int(tk.item()) == 256
    assert torch.equal(mp[:2].cpu(), torch.tensor([0, 1], dtype=torch.int32))
    assert_matches(ca, off, mp, tk, L, 128)


# ---------------------------------------------------------------- 5. E的规模
@pytest.mark.parametrize("E,K", [(1, 1), (64, 2), (1024, 2)], ids=lambda x: f"E{x}")
def test_expert_count(E, K):
    eid = rand_eid(256, K, E, seed=E)
    ca, off, mp, tk, L = run(eid, 4, E)
    assert_matches(ca, off, mp, tk, L, 4)


# ---------------------------------------------------------------- 6. 大尺寸对账
def test_random_large():
    eid = rand_eid(1024, 8, 64, seed=0)
    for B in (64, 128):
        ca, off, mp, tk, L = run(eid, B, 64)
        assert_matches(ca, off, mp, tk, L, B)


# ---------------------------------------------------------------- 7. 输出契约
def test_output_contract():
    eid = rand_eid(64, 2, 8, seed=1)
    ca, off, mp, tk, L = run(eid, 4, 8)

    for name, t in (("counts_aligned", ca), ("offsets", off), ("map", mp)):
        assert t.dtype == torch.int32, f"{name} dtype={t.dtype}"
        assert t.device.type == "cuda", f"{name}不在device上"

    assert isinstance(tk, torch.Tensor), "tk_pad必须是张量而不是python int"
    assert tk.dtype == torch.int32 and tk.device.type == "cuda"
    assert tk.dim() == 1 and tk.numel() == 1, "tk_pad约定为单元素张量"

    assert ca.shape == (8,)
    assert off.shape == (9,)
    assert mp.numel() == max_blocks(64, 2, 8, 4), "out_map长度必须是块数上界"
    assert mp.numel() >= int(tk.item()) // 4


# ---------------------------------------------------------------- 8. 预分配buffer
def test_prealloc_buffer():
    eid = rand_eid(32, 2, 8, seed=3)
    L = build_layout(eid.cpu(), 8, 4)
    counts = L.counts.to(DEV)
    n = max_blocks(32, 2, 8, 4)

    off_buf = torch.full((9,), 7, dtype=torch.int32, device=DEV)
    ca_buf = torch.full((8,), 7, dtype=torch.int32, device=DEV)
    mp_buf = torch.full((n,), 7, dtype=torch.int32, device=DEV)

    ca, off, mp, tk = scan_align(
        counts, 4, 32, 2,
        out_off=off_buf, out_c_aligned=ca_buf, out_map=mp_buf,
    )
    assert ca is ca_buf and off is off_buf and mp is mp_buf, "应原地写并返回同一批张量"
    nb = int(tk.item()) // 4
    assert torch.equal(off.cpu(), L.offsets)
    assert torch.equal(mp[:nb].cpu(), L.block_to_expert)
    if mp.numel() > nb:
        assert bool((mp[nb:] == 0).all()), "传入脏buffer时尾部必须被清零"


# ---------------------------------------------------------------- 9. 稳定性
def test_deterministic():
    eid = rand_eid(256, 4, 32, seed=4)
    counts = build_layout(eid.cpu(), 32, 8).counts.to(DEV)
    base = scan_align(counts, 8, 256, 4)
    for _ in range(10):
        cur = scan_align(counts, 8, 256, 4)
        for a, b in zip(base, cur):
            assert torch.equal(a, b), "重复调用结果不一致"


# ---------------------------------------------------------------- 10. 成本
def benchmark(T=8192, K=8, E=64, B=64):
    eid = rand_eid(T, K, E, seed=0)
    L = build_layout(eid.cpu(), E, B)
    counts = L.counts.to(DEV)

    tri_ms = do_bench(lambda: scan_align(counts, B, T, K))

    ref = counts.to(torch.int64)
    nb = int(L.tk_pad) // B

    def torch_ref():
        cal = ((ref + B - 1) // B) * B
        off = torch.cat([torch.zeros(1, dtype=torch.int64, device=DEV), cal.cumsum(0)])
        pos = torch.arange(nb, device=DEV, dtype=torch.int64) * B
        e = (off[1:][None, :] <= pos[:, None]).sum(1).to(torch.int32)
        return off, e

    torch_ms = do_bench(torch_ref)
    print(f"T={T} K={K} E={E} B={B} tk_pad={int(L.tk_pad)} | "
          f"triton {tri_ms*1e3:7.2f} us | torch {torch_ms*1e3:7.2f} us")


if __name__ == "__main__":
    torch.manual_seed(0)
    benchmark()
    benchmark(T=64, K=8)
    benchmark(B=128)
