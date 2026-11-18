"""K3（triton permute_rows）对账测试。

复用：
  - reference/layout_padded.build_layout         造 layout（含 padding 与哨兵）
  - reference/permute_rows.permute_rows          oracle 1（PyTorch 参考）
  - triton_cuda_test.triton_token_gather         oracle 2（已有 gather kernel）
  - triton_cuda_test.triton_token_gather.do_bench  计时

判据：元数据与搬运都是纯拷贝，必须 torch.equal（位级），不是 allclose。
"""

'''
(ai-infra-2) (base) hejiarui@server25:~/AI_infra_2$ .venv/bin/python -m tests.test_triton_permute_rows
T=8192 K=8 E=64 B=64 H=2048 torch.bfloat16 | triton   0.7871 ms   692.1 GB/s | torch   1.9785 ms   275.3 GB/s | tk_pad=67456
T=8192 K=8 E=64 B=64 H=2048 torch.float32 | triton   1.7848 ms   610.4 GB/s | torch   3.8968 ms   279.6 GB/s | tk_pad=67456
T=64 K=8 E=64 B=64 H=2048 torch.bfloat16 | triton   0.0366 ms   516.0 GB/s | torch   0.0936 ms   201.7 GB/s | tk_pad=4096
'''

import json
from pathlib import Path

import pytest
import torch

from ops.triton.permute import permute_rows as tri_permute
from reference.layout_padded import build_layout
from reference.permute_rows import permute_rows as ref_permute
from triton_cuda_test.triton_token_gather import do_bench, token_gather

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要 CUDA")

DEV = torch.device("cuda")
FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))


def rand_eid(T, K, E, seed=0, skew=False):
    if skew:
        return torch.zeros((T, K), dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])


def make(T, K, E, B, H, dtype=torch.float32, seed=0, skew=False):
    """返回 (x, perm, L)。L 在 CPU（给参考实现用），perm 在 GPU（给 kernel 用）。"""
    eid = rand_eid(T, K, E, seed=seed, skew=skew)
    L = build_layout(eid, E, B)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(T, H, generator=g).to(dtype).to(DEV)
    return x, L.perm.to(DEV), L


def ref(x, L):
    """PyTorch 参考，在 CPU 上算完再拿回来。"""
    return ref_permute(x.cpu(), L)


def oracle2(x, perm, L):
    """用已有的 token_gather 当第二参考：索引 clamp 后 gather，再把 pad 行清零。"""
    T, K = L.pos.shape
    idx = (perm // K).clamp(0, T - 1).to(torch.int64)
    y = token_gather(x, idx).clone()
    y[perm >= T * K] = 0
    return y


def assert_same(got, x, perm, L, tag=""):
    want = ref(x, L).to(DEV)
    assert torch.equal(got, want), f"{tag} 与 PyTorch 参考不位级相等"

    got2 = oracle2(x, perm, L)
    assert torch.equal(got, got2), f"{tag} 与 token_gather 参考不位级相等"

    T, K = L.pos.shape
    pad = perm >= T * K
    if bool(pad.any()):
        assert torch.equal(got[pad], torch.zeros_like(got[pad])), f"{tag} padding 行不是全 0"


@pytest.mark.parametrize("B", [c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def test_fixture_bitwise(B):
    """fixture 的 4T/3E/K=2，X 用随机数（不能用 arange：X[0,0]=0 会掩盖丢行）。"""
    eid = torch.tensor(_D["expert_ids"], dtype=torch.long)
    L = build_layout(eid, _D["E"], B)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(_D["T"], _D["H"], generator=g).to(DEV)
    perm = L.perm.to(DEV)

    got = tri_permute(x, perm, _D["K"])
    assert_same(got, x, perm, L, tag=f"fixture B={B}")


@pytest.mark.parametrize("B", [4, 2])
def test_padding_rows_are_zero(B):
    """pad 行必须是"写 0"，不是"不写"：out 预填 NaN 后必须被全部覆盖。"""
    H = 32
    x, perm, L = make(T=64, K=4, E=8, B=B, H=H)
    T, K = L.pos.shape
    tk_pad = perm.numel()
    out = torch.full((tk_pad, H), float("nan"), device=DEV, dtype=x.dtype)

    got = tri_permute(x, perm, K, out=out)
    assert torch.equal(got, out), "传 out 时应原地写并返回同一个张量"
    assert not torch.isnan(got).any(), "有行没被写到（NaN 残留）"
    pad = perm >= T * K
    assert torch.equal(got[pad], torch.zeros_like(got[pad])), "padding 行不是 0"


@pytest.mark.parametrize("H", [1, 3, 2047, 2048], ids=lambda h: f"H{h}")
def test_h_shapes(H):
    x, perm, L = make(T=257, K=4, E=16, B=32, H=H)
    got = tri_permute(x, perm, L.pos.shape[1])
    assert_same(got, x, perm, L, tag=f"H={H}")


def test_tk_pad_not_multiple_of_block():
    """tk_pad 不是 BLOCK_T 的倍数（grid 尾部掩码）。"""
    x, perm, L = make(T=3, K=1, E=4, B=1, H=8)
    assert perm.numel() % 16 != 0
    got = tri_permute(x, perm, 1)
    assert_same(got, x, perm, L, tag="tk_pad=3")


def test_empty_inputs():
    x0 = torch.randn(0, 8, device=DEV)
    perm0 = torch.empty(0, dtype=torch.int32, device=DEV)
    assert tri_permute(x0, perm0, 1).shape == (0, 8)

    x1 = torch.randn(4, 0, device=DEV)
    perm1 = torch.tensor([0, 4, 8, 8, 1, 2, 6, 8, 3, 5, 7, 8], dtype=torch.int32, device=DEV)
    out = tri_permute(x1, perm1, 2)
    assert out.shape == (12, 0)


@pytest.mark.parametrize(
    "tag,kw",
    [
        ("empty_experts", dict(T=64, K=2, E=64, B=32, H=64)),
        ("one_expert_all", dict(T=128, K=1, E=64, B=64, H=64, skew=True)),
        ("TK_eq_E", dict(T=8, K=1, E=8, B=4, H=8)),
    ],
)
def test_layout_shapes(tag, kw):
    x, perm, L = make(**kw)
    got = tri_permute(x, perm, L.pos.shape[1])
    assert_same(got, x, perm, L, tag=tag)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_dtypes(dtype):
    x, perm, L = make(T=128, K=2, E=8, B=64, H=128, dtype=dtype)
    got = tri_permute(x, perm, 2)
    assert got.dtype == dtype
    assert_same(got, x, perm, L, tag=str(dtype))


def test_non_contiguous_input():
    g = torch.Generator().manual_seed(3)
    wide = torch.randn(64, 128, generator=g).to(DEV)
    x = wide[:, ::2]  # (64, 64) 非连续
    assert not x.is_contiguous()
    _, perm, L = make(T=64, K=2, E=8, B=32, H=64)
    got = tri_permute(x, perm, 2)
    assert_same(got, x, perm, L, tag="non-contiguous")


def test_perm_int64_and_non_contiguous():
    x, perm, L = make(T=32, K=2, E=8, B=16, H=16)
    perm64 = perm.to(torch.int64)
    assert torch.equal(tri_permute(x, perm64, 2), ref(x, L).to(DEV))

    padded = torch.zeros(perm.numel() * 2, dtype=torch.int32, device=DEV)
    padded[::2] = perm
    view = padded[::2]
    assert not view.is_contiguous()
    assert torch.equal(tri_permute(x, view, 2), ref(x, L).to(DEV))


def test_deterministic():
    x, perm, L = make(T=128, K=4, E=16, B=32, H=64)
    base = tri_permute(x, perm, 4)
    for _ in range(10):
        assert torch.equal(tri_permute(x, perm, 4), base)


def _gbps(T, K, H, tk_pad, elem_size, ms):
    nbytes = (T * K + tk_pad) * H * elem_size
    return nbytes / (ms * 1e-3) / 1e9


def benchmark(T=8192, K=8, E=64, B=64, H=2048, dtype=torch.bfloat16):
    x, perm, L = make(T, K, E, B, H, dtype=dtype)
    tk_pad = perm.numel()
    out = torch.empty((tk_pad, H), dtype=dtype, device=DEV)

    tri_ms = do_bench(lambda: tri_permute(x, perm, K, out=out))

    # 纯 torch 基线：一次 gather + pad 清零（同语义，不同实现）
    idx = (perm // K).clamp(0, T - 1).to(torch.int64)

    def torch_naive():
        y = x[idx]
        y[perm >= T * K] = 0
        return y

    torch_ms = do_bench(torch_naive)

    print(
        f"T={T} K={K} E={E} B={B} H={H} {dtype} | "
        f"triton {tri_ms:8.4f} ms {_gbps(T, K, H, tk_pad, x.element_size(), tri_ms):7.1f} GB/s | "
        f"torch {torch_ms:8.4f} ms {_gbps(T, K, H, tk_pad, x.element_size(), torch_ms):7.1f} GB/s | "
        f"tk_pad={tk_pad}"
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    for kw in (
        dict(H=2048, dtype=torch.bfloat16),
        dict(H=2048, dtype=torch.float32),
        dict(T=64, K=8, H=2048, dtype=torch.bfloat16),   # decode 小 T
    ):
        benchmark(**kw)
