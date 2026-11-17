"""
1. fixture 逐字段对账（手算值，含 dtype）；
2. 四条不变量（Σc=TK / offsets 是 c' 前缀和 / 双射 / perm∘pos=id + 块归属）；
3. 两个边界（空专家、B=1 与 W1 实现交叉验证）。
"""

'''
FF....                                                                                                                                                                                      [100%]
============================================================================================ FAILURES =============================================================================================
____________________________________________________________________________________ test_matches_fixture[B4] _____________________________________________________________________________________

L = layout(counts=tensor([2, 3, 3], dtype=torch.int32), counts_aligned=tensor([4, 4, 4], dtype=torch.int32), offsets=tenso...1,  9],
        [ 6, 10]], dtype=torch.int32), block_to_expert=tensor([0, 1, 2]), tk_pad=tensor(12, dtype=torch.int32))
case = {'B': 4, 'counts': [2, 3, 3], 'counts_aligned': [4, 4, 4], 'offsets': [0, 4, 8, 12], ...}

    def test_matches_fixture(L, case):
        _eq(L.counts, case["counts"], "counts")
        _eq(L.counts_aligned, case["counts_aligned"], "counts_aligned")
        _eq(L.offsets, case["offsets"], "offsets")
        _eq(L.perm, case["perm"], "perm")
        _eq(L.pos, case["pos"], "pos")
>       _eq(L.block_to_expert, case["block_to_expert"], "block_to_expert")

tests/test_layout_padded.py:44: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

got = tensor([0, 1, 2]), want = [0, 1, 2], name = 'block_to_expert'

    def _eq(got, want, name):
>       assert got.dtype == torch.int32, f"{name}: dtype={got.dtype}，契约要求 int32"
E       AssertionError: block_to_expert: dtype=torch.int64，契约要求 int32
E       assert torch.int64 == torch.int32
E        +  where torch.int64 = tensor([0, 1, 2]).dtype
E        +  and   torch.int32 = torch.int32

tests/test_layout_padded.py:34: AssertionError
____________________________________________________________________________________ test_matches_fixture[B2] _____________________________________________________________________________________

L = layout(counts=tensor([2, 3, 3], dtype=torch.int32), counts_aligned=tensor([2, 4, 4], dtype=torch.int32), offsets=tenso...7],
        [4, 8]], dtype=torch.int32), block_to_expert=tensor([0, 1, 1, 2, 2]), tk_pad=tensor(10, dtype=torch.int32))
case = {'B': 2, 'counts': [2, 3, 3], 'counts_aligned': [2, 4, 4], 'offsets': [0, 2, 6, 10], ...}

    def test_matches_fixture(L, case):
        _eq(L.counts, case["counts"], "counts")
        _eq(L.counts_aligned, case["counts_aligned"], "counts_aligned")
        _eq(L.offsets, case["offsets"], "offsets")
        _eq(L.perm, case["perm"], "perm")
        _eq(L.pos, case["pos"], "pos")
>       _eq(L.block_to_expert, case["block_to_expert"], "block_to_expert")

tests/test_layout_padded.py:44: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

got = tensor([0, 1, 1, 2, 2]), want = [0, 1, 1, 2, 2], name = 'block_to_expert'

    def _eq(got, want, name):
>       assert got.dtype == torch.int32, f"{name}: dtype={got.dtype}，契约要求 int32"
E       AssertionError: block_to_expert: dtype=torch.int64，契约要求 int32
E       assert torch.int64 == torch.int32
E        +  where torch.int64 = tensor([0, 1, 1, 2, 2]).dtype
E        +  and   torch.int32 = torch.int32

tests/test_layout_padded.py:34: AssertionError
===================================================================================== short test summary info =====================================================================================
FAILED tests/test_layout_padded.py::test_matches_fixture[B4] - AssertionError: block_to_expert: dtype=torch.int64，契约要求 int32
FAILED tests/test_layout_padded.py::test_matches_fixture[B2] - AssertionError: block_to_expert: dtype=torch.int64，契约要求 int32
2 failed, 4 passed in 1.70s
'''

import json
from pathlib import Path

import pytest
import torch

from reference.layout_combine import layout_combine
from reference.layout_padded import build_layout

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
_D = json.loads((FIXTURES / "layout_padded_4t3e2.json").read_text(encoding="utf-8"))
EID = torch.tensor(_D["expert_ids"], dtype=torch.int64)
T, K, E = _D["T"], _D["K"], _D["E"]
TK = T * K


@pytest.fixture(params=[c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def case(request):
    return next(c for c in _D["cases"] if c["B"] == request.param)


@pytest.fixture
def L(case):
    return build_layout(EID, E, case["B"])


def _eq(got, want, name):
    assert got.dtype == torch.int32, f"{name}: dtype={got.dtype}，契约要求 int32"
    assert got.tolist() == want, f"{name} 与手算不符\n  got ={got.tolist()}\n  want={want}"


def test_matches_fixture(L, case):
    _eq(L.counts, case["counts"], "counts")
    _eq(L.counts_aligned, case["counts_aligned"], "counts_aligned")
    _eq(L.offsets, case["offsets"], "offsets")
    _eq(L.perm, case["perm"], "perm")
    _eq(L.pos, case["pos"], "pos")
    _eq(L.block_to_expert, case["block_to_expert"], "block_to_expert")
    assert int(L.tk_pad) == case["tk_pad"]


def test_invariants(L, case):
    B = case["B"]
    flat = EID.reshape(-1)

    # 1) 总量守恒
    assert int(L.counts.sum()) == TK

    # 2) offsets 是 counts_aligned 的 exclusive 前缀和
    assert torch.equal(
        (L.offsets[1:] - L.offsets[:-1]).to(torch.int32),
        L.counts_aligned.to(torch.int32),
    )
    assert int(L.offsets[0]) == 0 and int(L.offsets[-1]) == int(L.tk_pad)
    assert int(L.tk_pad) % B == 0
    assert int(L.tk_pad) <= TK + E * (B - 1)

    # 3) perm 在 [0,TK) 上是双射：无重复、无遗漏
    p = L.perm
    assert torch.equal(p[p < TK].sort().values, torch.arange(TK, dtype=p.dtype))

    # 4) pos 是 perm 的逆，且不指向 padding 行
    assert torch.equal(p[L.pos.reshape(-1)], torch.arange(TK, dtype=p.dtype))

    # 5) 每块的所有真实行都属于该块声明的专家（抓 block_to_expert 语义错）
    for b, e in enumerate(L.block_to_expert.tolist()):
        rows = p[b * B:(b + 1) * B]
        real = rows[rows < TK]
        assert bool((flat[real] == e).all())


def test_empty_experts():
    """E=8 只用 0/3/7。bincount 少 minlength= 会在这里立刻暴露。"""
    eid = torch.tensor([[0, 3], [7, 0], [3, 0], [0, 0]], dtype=torch.int64)
    L = build_layout(eid, 8, 4)
    _eq(L.counts, [5, 0, 0, 2, 0, 0, 0, 1], "counts")
    for e in range(8):
        if int(L.counts[e]) == 0:
            assert int(L.offsets[e]) == int(L.offsets[e + 1]), f"空专家 {e} 不是零长段"


def test_b1_matches_w1_layout():
    """B=1 必须退化成 W1 的 layout_combine（两份独立实现对账）。"""
    d = json.loads((FIXTURES / "hand_case_4t3e2.json").read_text(encoding="utf-8"))
    eid = torch.tensor(d["expert_ids"], dtype=torch.int64)
    _, w1 = layout_combine(d["expert_ids"], d["routing_weights"], d["expert_outputs"], d["E"])

    L = build_layout(eid, d["E"], 1)
    assert L.counts.tolist() == w1["counts"]
    assert L.offsets.tolist() == w1["offsets"]
    assert int(L.tk_pad) == d["T"] * d["K"]
    assert L.perm.tolist() == [t * K + k for t, k in w1["perm"]]

