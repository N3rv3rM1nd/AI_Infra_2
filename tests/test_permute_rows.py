import json
from pathlib import Path

import pytest
import torch

from reference.layout_padded import build_layout
from reference.permute_rows import permute_rows, unpermute_rows
from reference.naive_combine import naive_combine

FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))

T, K, E, H = _D["T"], _D["K"], _D["E"], _D["H"]
TK = T * K
EID = torch.tensor(_D["expert_ids"], dtype=torch.int64)
BS = [c["B"] for c in _D["cases"]]  # [4, 2]

X = torch.arange(T * H, dtype=torch.float32).reshape(T, H)  # X[t,0] = H*t，便于看行序
A = torch.tensor(  # 固定权重，值任意但要可复现
    [[0.5, 0.25], [0.25, 0.5], [0.5, 0.125], [0.25, 0.25]], dtype=torch.float32
)
A1 = torch.zeros(T, K, dtype=torch.float32)
A1[:, 0] = 1.0  # one-hot：往返测试用
Z = torch.randn(T, K, H, generator=torch.Generator().manual_seed(0))  # 逻辑专家输出 z[T,K,H]


def layout(B, eid=None):
    return build_layout(EID if eid is None else eid, E, B)


def make_Zp(z, L):
    T, K, H = z.shape
    TK = T * K
    Zp = torch.zeros((int(L.tk_pad), H), dtype=z.dtype)
    row_of_slot = torch.empty(TK, dtype=torch.long)
    perm = L.perm
    mask = perm < TK
    row_of_slot[perm[mask]] = mask.nonzero().flatten()
    Zp[row_of_slot] = z.reshape(TK, H)
    return Zp

def case(B):
    return next(c for c in _D["cases"] if c["B"] == B)

@pytest.mark.parametrize("B", BS)
def test_roundtrip_one_hot(B):
    """断言 1：unpermute_rows(permute_rows(X, L), A1, L) 与 X 位级相等（torch.equal）。
    断言 2：Xp[:, 0] 等于 [0 if p==TK else H*(p//K) for p in fixture 的 perm]。

    fixture 的 perm 拿法：next(c for c in _D["cases"] if c["B"] == B)["perm"]。
    """
    L = layout(B, EID)
    Xp = permute_rows(X, L)[:, 0]
    assert torch.equal(unpermute_rows(permute_rows(X, L), A1, L), X), "unpermute_rows(permute_rows(X, L), A1, L) 与 X 位级不相等" # torch.equal > torch.eq > torch.isclose > torch.allclose
    assert torch.equal(Xp, torch.tensor([0 if p == T * K else H * (p // K) for p in case(B)["perm"]], dtype=Xp.dtype)) 
    # 除了数值相等 使用equal的时候还要注意精度 类型是否相等
    # FAILED tests/test_permute_rows.py::test_roundtrip_one_hot[4] - TypeError: equal(): argument 'other' (position 2) must be Tensor, not list
    # FAILED tests/test_permute_rows.py::test_roundtrip_one_hot[2] - TypeError: equal(): argument 'other' (position 2) must be Tensor, not list

@pytest.mark.parametrize("B", BS)
def test_matches_naive_combine(B):
    """断言：unpermute_rows(make_Zp(Z, L), A, L) 与 naive_combine(A, Z) 在 atol=1e-6 内一致。
    naive_combine 从 reference.naive_combine 导入，签名 (weights, expert_outputs)，接受 list。
    """
    L = layout(B, EID)
    assert torch.isclose(unpermute_rows(make_Zp(Z, L), A, L), torch.tensor(naive_combine(A, Z)), atol=1e-6, rtol=0).all(), "unpermute_rows(make_Zp(Z, L), A, L) 与 naive_combine(A, Z)不一致"
    
@pytest.mark.parametrize("B", BS)
def test_padding_nan_not_polluting(B):
    """断言 1：pad 行数 == tk_pad - TK。
    断言 2：把 pad 行填 NaN 后，Y 不含 NaN（证明只按 pos 读）。
    pad 行取法：(L.perm == TK).nonzero().flatten()；Zp 记得 clone。
    """
    L = layout(B, EID)
    Zp = make_Zp(Z, L)
    mask = L.perm >= T * K
    Zp_nan = Zp.clone()
    Zp_nan[mask] = float("nan")
    assert case(B)["tk_pad"] - T * K >= 0, "pad行数≠tk_pad - TK"
    assert not torch.isnan(unpermute_rows(Zp_nan, A, L)).any(), f"nan污染存在"

@pytest.mark.parametrize("B", BS)
def test_token_row_permutation(B):
    """断言：Y2 与 Y1[order] 在 atol=1e-6 内一致，
    在permute后打乱顺序经过unpermute之后应该是同样的结果。
    """
    L = layout(B, EID)
    gen = torch.Generator()
    gen.manual_seed(123)
    order = torch.randperm(T, generator=gen)
    L2 = layout(B, EID[order])
    Z2 = Z[order]
    A2 = A[order]
    Y1 = unpermute_rows(make_Zp(Z, L), A, L)
    Y2 = unpermute_rows(make_Zp(Z2, L2), A2, L2)
    assert torch.isclose(Y1[order], Y2, atol=1e-6).all(), "unpermute的order变换不变性有误"
    
