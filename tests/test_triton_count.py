"""
K1 kernel测试
复用：
triton_cuda_test.triton_token_gather.do_bench 计时
reference/layout_padded.build_layout 得到参考counts
fixture/layout_padded_4t3e2.json 数据
tests.test_triton_permute_rows.rand_eid() / make() / assert_* 
"""

'''
T=8192 K=8 TK=65536 E=8 |triton   50.91 us    5.1 GB/s |torch   58.98 us
T=8192 K=8 TK=65536 E=64 |triton   70.02 us    3.7 GB/s |torch   63.82 us
T=8192 K=8 TK=65536 E=256 |triton   70.40 us    3.7 GB/s |torch   67.34 us
T=64 K=8 TK=512 E=64 |triton   27.40 us    0.1 GB/s |torch   49.75 us
'''
import json
from pathlib import Path

import pytest
import torch

from ops.triton.count import count_experts
from triton_cuda_test.triton_token_gather import do_bench
from reference.layout_padded import build_layout, layout
from tests.test_triton_permute_rows import make, assert_same
# 历史bug1: 曾经直接import那个rand_eid, 它返回CPU张量, 设备转换在旁边的make里.
# 错误写法: from tests.test_triton_permute_rows import rand_eid
# 现象: ValueError: Pointer argument cannot be accessed from Triton, cpu tensor提示.
# 现在import后自己包一层to DEV.
from tests.test_triton_permute_rows import rand_eid as _rand_eid_cpu

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要 CUDA")

DEV = torch.device("cuda")
FIX = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "layout_padded_4t3e2.json"
_D = json.loads(FIX.read_text(encoding="utf-8"))


def rand_eid(T, K, E, seed=0, skew=False):
    """复用test_triton_permute_rows的生成器, 但那个版本返回CPU张量, 这里补上device."""
    return _rand_eid_cpu(T, K, E, seed=seed, skew=skew).to(DEV)

def ref_counts(eid, E):
    flat = eid.reshape(-1).to(torch.int64).cpu()
    return torch.bincount(flat, minlength=E).to(torch.int32).to(DEV)

@pytest.mark.parametrize("B", [c["B"] for c in _D["cases"]], ids=lambda b: f"B{b}")
def test_fixture(B):
    eid = torch.tensor(_D["expert_ids"], dtype=torch.long, device=DEV)
    got = count_experts(eid, _D["E"])
    assert torch.equal(got, torch.tensor([2, 3, 3], dtype=torch.int32, device=DEV))
    L = build_layout(eid.cpu(), _D["E"], B)
    assert torch.equal(got.cpu(), L.counts), "与layout的counts不一致"

@pytest.mark.parametrize("T,K,E", [(1, 1, 1), (7, 3, 5), (257, 8, 64), (1024, 2, 128)])
def test_random_against_bincount(T, K, E):
    eid = rand_eid(T, K, E)
    got = count_experts(eid, E)
    assert torch.equal(got, ref_counts(eid, E))
    assert int(got.sum()) == T * K, "总量不守恒"

def test_empty_experts_bin0():
    """只用0和63专家，检查尾部mask是否处理好"""
    E = 64
    eid = torch.zeros((16, 2), dtype=torch.long, device=DEV)
    eid[:, 1] = E - 1
    got = count_experts(eid, E)
    expect = torch.zeros(E, dtype=torch.int32, device=DEV)
    expect[0] = 16
    expect[E - 1] = 16
    assert torch.equal(got, expect), f"bin0={int(got[0])}, expected=16"

def test_skew_single_expert():
    T, K, E = 512, 4, 32
    eid = rand_eid(T, K, E, skew=True)
    got = count_experts(eid, E)
    expect = torch.zeros(E, dtype=torch.int32, device=DEV)
    expect[0] = T * K
    assert torch.equal(got, expect), "专家路由偏斜时加法因为竞争而出现错误"    

@pytest.mark.parametrize("TK", [1, 63, 64, 65, 1000], ids=lambda n: f"TK{n}")
def test_tk_boundaries(TK):
    """TK并非block整数倍的情况 TK < BLOCK TK >> BLOCK"""
    E = 16

    # 历史bug2: 曾经写k等于4并断言TK对k取模为0, TK等于1/63/65被自己的断言挡住.
    k = 1
    eid = rand_eid(TK // k, k, E)
    got = count_experts(eid, E)
    assert torch.equal(got, ref_counts(eid, E))

def test_tk_zero():
    E = 8
    eid = torch.empty((0, 1), dtype=torch.long, device=DEV)
    got = count_experts(eid, E)
    assert torch.equal(got, torch.zeros(E, dtype=torch.int32, device=DEV))

@pytest.mark.parametrize("E,K", [(1, 1), (64, 2), (1024, 2)], ids=lambda x: f"E{x}")
def test_num_bins_boundary(E, K):
    """num_bins 要么是 2 的幂，要么被 PAD_E 补齐；1024 是单 block 上限。"""
    eid = rand_eid(256, K, E, seed=E)
    got = count_experts(eid, E)
    assert torch.equal(got, ref_counts(eid, E))


@pytest.mark.parametrize("E", [3, 5, 6, 7], ids=lambda e: f"E{e}")
def test_num_bins_not_power_of_two(E):
    """tl.histogram 要求 num_bins 是 2 的幂：非 2 的幂必须靠 PAD_E + mask 撑住。"""
    eid = rand_eid(128, 2, E, seed=E)
    got = count_experts(eid, E)
    assert torch.equal(got, ref_counts(eid, E))

@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_ids_dtype(dtype):
    eid = rand_eid(128, 2, 16).to(dtype)
    got = count_experts(eid, 16)
    assert torch.equal(got, ref_counts(eid, 16))

def test_output_contract():
    eid = rand_eid(64, 2, 8)
    got = count_experts(eid, 8)
    assert got.dtype == torch.int32, f"counts dtype={got.dtype}，契约要 int32"
    # 历史bug3: 曾经写got.device等于DEV, 恒为False, 因为cuda:0与cuda的index不同.
    # 错误写法: assert got.device == DEV
    assert got.device.type == DEV.type, "counts必须留在device上"
    assert got.shape == (8,)

def test_deterministic_and_idempotent():
    """重复运行是否仍然确定 幂等性 counts是否清零"""
    eid = rand_eid(256, 4, 32)
    base = count_experts(eid, 32)
    for _ in range(10):
        assert torch.equal(count_experts(eid, 32), base), "重复调用结果不一致"
    
    out = torch.empty(32, dtype=torch.int32, device=DEV)
    for _ in range(3):
        got = count_experts(eid, 32, out=out)
        assert torch.equal(got, base), "复用out不会发生累加错误"

def _gbps(TK, E, ms, elem=4):
    return (TK * elem + E * elem) / (ms * 1e-3) / 1e9

def benchmark(T=8192, K=8, E=64):
    eid = rand_eid(T, K, E)
    out = torch.zeros(E, dtype=torch.int32, device=DEV)
    ref = torch.zeros(E, dtype=torch.int64, device=DEV)

    tri_ms = do_bench(lambda: count_experts(eid, E, out=out))

    # 历史bug4: torch.bincount没有out参数, 传out会TypeError.
    # 错误写法: torch.bincount(eid.reshape(-1), minlength=E, out=ref)
    torch_ms = do_bench(lambda: torch.bincount(eid.reshape(-1), minlength=E))

    print(
        f"T={T} K={K} TK={T*K} E={E} |"
        f"triton {tri_ms*1e3:7.2f} us {_gbps(T*K, E, tri_ms):6.1f} GB/s |"
        f"torch {torch_ms*1e3:7.2f} us"
    )

if __name__ == "__main__":
    torch.manual_seed(0)
    for E in (8, 64, 256):
        benchmark(E=E)
    benchmark(T=64, K=8, E=64)