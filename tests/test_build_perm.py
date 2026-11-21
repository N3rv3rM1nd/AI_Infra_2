"""build_perm 对账测试.

契约:
  - perm 在 [0,TK) 上是双射, padding 槽为哨兵 TK
  - pos 是 perm 的逆: perm[pos] == arange(TK)
  - 段内顺序未定义, 因此不比较 perm 的元素值, 只比较段集合与逆关系

复用:
  - reference.layout_padded.build_layout 提供 off/cnt/tk_pad
  - ops.triton.scan_align.max_blocks 提供分配上界
"""
import json
from pathlib import Path

import pytest
import torch

from ops.triton.build_perm import build_perm
from ops.triton.scan_align import max_blocks
from reference.layout_padded import build_layout

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要CUDA")

DEV = torch.device("cuda")
FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))

def run(eid, E, B, perm=None, pos=None):
    eid = eid.to(torch.int32) if eid.dtype != torch.int32 else eid
    L = build_layout(eid.cpu(), E, B)
    T, K = eid.shape
    n = max_blocks(T, K, E, B) * B
    perm, pos = build_perm(
        eid, L.offsets.to(DEV), L.counts.to(DEV),
        L.tk_pad.reshape(1).to(DEV),
        n, perm=perm, pos=pos
    )
    return perm, pos, L, n

def check(perm, pos, eid, L, n):
    T, K = eid.shape
    TK = T * K
    off = L.offsets.to(DEV).to(torch.int64)
    cnt = L.counts.to(DEV).to(torch.int64)

    assert perm.numel() == n, f"perm长度应为{n}，实际{perm.numel()}"
    assert pos.shape == (T, K)
    assert perm.dtype == torch.int32 and pos.dtype == torch.int32

    rows = pos.reshape(-1)
    e = eid.reshape(-1).long()
    lo = off[e]
    hi = lo + cnt[e]
    assert bool(((rows >= lo) & (rows < hi)).all()), "行号不在所属专家段内"

    arange = torch.arange(TK, dtype=torch.int32, device=DEV)
    assert torch.equal(perm[rows], arange), "perm[pos]不等于arange"

    valid = perm[perm < TK]
    assert valid.numel() == TK, "有效槽数不等于TK"
    assert torch.equal(valid.sort().values, arange), "perm在[0, TK)上不是双射"

    for x in range(L.counts.numel()):
        s, t = int(off[x]), int(off[x + 1])
        nreal = int(cnt[x])
        seg = perm[s:t]
        assert bool((seg[nreal:] == TK).all()), f"专家{x}的padding槽不是哨兵"

@pytest.mark.parametrize("B", [c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def test_fixture(B):
    eid = torch.tensor(_D["expert_ids"], dtype=torch.long, device=DEV)
    perm, pos, L, n = run(eid, _D["E"], B)
    check(perm, pos, eid, L, n)

def test_empty_first_expert():
    eid = torch.tensor([[1, 2], [1, 2], [2, 1]], dtype=torch.long, device=DEV)
    perm, pos, L, n = run(eid, 3, 4)
    assert int(L.counts[0]) == 0
    check(perm, pos, eid, L, n)

def test_empty_middle_expert():
    eid = torch.tensor([[0, 2], [2, 0], [0, 2]], dtype=torch.long, device=DEV)
    perm, pos, L, n = run(eid, 3, 4)
    assert int(L.counts[1]) == 0
    check(perm, pos, eid, L, n)

def test_skew_single_expert():
    eid = torch.zeros((128, 2), dtype=torch.long, device=DEV)
    perm, pos, L, n = run(eid, 8, 64)
    assert int(L.counts[0]) == 256
    check(perm, pos, eid, L, n)

def test_every_expert_used_once():
    E = 8
    eid = torch.arange(E, dtype=torch.long, device=DEV).reshape(E, 1)
    perm, pos, L, n = run(eid, E, 4)
    check(perm, pos, eid, L, n)

def test_tk_not_multiple_of_block():
    """TK不能被block整除"""
    eid = torch.randint(0, 8, (257, 1), device=DEV, dtype=torch.long)
    perm, pos, L, n = run(eid, 8, 16)
    check(perm, pos, eid, L, n)

def test_large_tk_covers_all_slots():
    """TK=2e5超过单program覆盖范围"""
    T, K, E = 25000, 8, 64
    eid = torch.randint(0, E, (T, K), device=DEV, dtype=torch.long)
    perm, pos, L, n = run(eid, E, 64)
    check(perm, pos, eid, L, n)

def test_block_larger_than_bucket():
    eid = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=DEV)
    perm, pos, L, n = run(eid, 2, 128)
    check(perm, pos, eid, L, n)

def test_prealloc_buffers():
    eid = torch.randint(0, 16, (64, 2), device=DEV, dtype=torch.long).to(torch.int32)
    L = build_layout(eid.cpu(), 16, 32)
    n = max_blocks(64, 2, 16, 32) * 32
    TK = 64 * 2

    perm_buf = torch.full((n,), TK, dtype=torch.int32, device=DEV)
    pos_buf = torch.zeros((64, 2), dtype=torch.int32, device=DEV)

    perm, pos = build_perm(
        eid, L.offsets.to(DEV), L.counts.to(DEV), L.tk_pad.reshape(1).to(DEV),
        n, perm=perm_buf, pos=pos_buf,
    )
    
    assert perm is perm_buf and pos is pos_buf, "未原地写进buffer"
    check(perm, pos, eid, L, n)

def test_repeat_keeps_segments_same():
    """perm不同slot集合不变"""
    eid = torch.randint(0, 16, (128, 4), device=DEV, dtype=torch.long)
    L = build_layout(eid.cpu(), 16, 32)
    off = L.offsets.to(DEV).to(torch.int64)
    cnt = L.counts.to(DEV).to(torch.int64)

    p1, s1, _, n = run(eid, 16, 32)
    p2, s2, _, n2 = run(eid, 16, 32)
    assert n == n2

    for x in range(L.counts.numel()):
        a, b = int(off[x]), int(off[x] + cnt[x])
        assert torch.equal(p1[a:b].sort().values, p2[a:b].sort().values), f"专家{x}发生变化"

    check(p1, s1, eid, L, n)
    check(p2, s2, eid, L, n2)

def test_reject_wrong_dtype():
    eid = torch.zeros((4, 2), dtype=torch.long, device=DEV)
    L = build_layout(eid.cpu(), 3, 4)
    with pytest.raises(AssertionError):
        build_perm(eid, L.offsets.long().to(DEV), L.counts.to(DEV),
                   L.tk_pad.reshape(1).to(DEV), 32)

def test_reject_cpu_input():
    eid = torch.zeros((4, 2), dtype=torch.long)
    off = torch.zeros(4, dtype=torch.int32)
    cnt = torch.zeros(3, dtype=torch.int32)
    tk = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(AssertionError):
        build_perm(eid, off, cnt, tk, 32)
        