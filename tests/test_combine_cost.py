"""时间必须在独占窗口测; 字节数是纯结构的, 任何时候都能断言,
而且它比时间更稳定 —— 形状一变就会红, 提醒你重算.
"""
import pytest
import torch

from ops.triton.pipeline import organize_tokens
from ops.triton.scan_align import max_blocks

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="need CUDA")

DEV = torch.device("cuda")

def _setup(T, K, E, B, H, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(0)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    eid = torch.stack(rows).to(DEV)
    X = torch.randn(T, H, generator=g).to(dtype).to(DEV)
    gl, Xp = organize_tokens(eid, X, B, E)
    return gl, Xp, X

def test_metadata_bytes():
    """metadata总量 = (2E + (E + 1) + 块数上界 + len(perm) + T * K) * 4"""
    T, K, E, B, H = 1024, 8, 64, 64, 512
    gl, Xp, X = _setup(T, K, E, B, H)

    nb = max_blocks(T, K, E, B)
    n_rows = nb * B
    actual = sum(t.numel() for t in (
        gl.counts, gl.counts_aligned, gl.offsets,
        gl.block_to_expert, gl.perm, gl.pos
    )) * 4
    expect = (E + E + (E + 1) + nb + n_rows + T * K) * 4

    assert actual == expect, f"metadata字节{actual} != ref{expect}"
    assert gl.block_to_expert.numel() == nb
    assert gl.perm.numel() == n_rows
    assert Xp.numel() == n_rows * H

def test_capacity_overhead():
    """capacity分配相对真实长度浪费"""
    T, K, E, B, H = 1024, 8, 64, 64, 512
    gl, Xp, X = _setup(T, K, E, B, H)

    tkp = int(gl.tk_pad.item())
    n_rows = gl.perm.numel()
    assert tkp <= n_rows <= tkp + E * B, "上界公式计算错误 TK + E(B - 1)"
    assert (n_rows - tkp) <= E * (B - 1)

@pytest.mark.parametrize("K", [2, 4, 8], ids=lambda k: f"K{k}")
def test_move_bytes_ratio(K):
    """A: 物化 [T,K,H] 后乘权重再归约, 读+写+读+写 ≈ 3*T*K*H*b
    B: 读 T*K*H*b + 写 T*H*b"""
    b = 2 # bf16
    T, H = 8192, 2048
    a_bytes = 3 * T * K * H * b + T * H * b # r(Zp) w(Z) r(Z) w(Y)
    b_bytes = T * K * H * b + T * H * b # r(Zp) w(Y)
    ratio = a_bytes / b_bytes
    assert a_bytes * (K + 1) == b_bytes * (3 * K + 1), f"比值应为 (3K+1)/(K+1) got{ratio}"
    assert a_bytes > b_bytes
    if K == 8:
        assert a_bytes == 838860800 and b_bytes == 301989888