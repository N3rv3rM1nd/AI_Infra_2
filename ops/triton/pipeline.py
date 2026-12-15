"""Triton 数据组织路径: counts -> 对齐scan -> 按专家重排行.

expert_ids[T,K] + X[T,H] + B
  -> K1 counts[E]
  -> K2a counts_aligned, offsets, tk_pad
  -> K2b block_to_expert
  -> K4 build_perm  perm/pos
  -> K3 Xp[capacity, H]

D2H 现状: 窗口内 0 次.
  上一版有两次: 1 Pageable 来自 reference 兜底的 expert_ids.cpu();
  1 Pinned 来自 tk_pad 回读定 grid. 两者已在 11-21 消除:
  perm 改由 build_perm 产出, grid 改按上界启动并用 device 守卫.
"""


from dataclasses import dataclass

import torch
import triton

from ops.triton.build_perm import kernel_build_perm
from ops.triton.count import kernel_count
from ops.triton.permute import kernel_permute_rows
from ops.triton.scan_align import kernel_scan_align_a, kernel_scan_align_b, max_blocks

@dataclass
class GpuLayout:
    counts: torch.Tensor          # [E] int32
    counts_aligned: torch.Tensor  # [E] int32
    offsets: torch.Tensor         # [E+1] int32
    block_to_expert: torch.Tensor # [块数上界] int32, 前 tk_pad//B 项有效
    tk_pad: torch.Tensor          # [1] int32
    perm: torch.Tensor            # [tk_pad] int32
    pos: torch.Tensor             # [T, K] int32
    block_size: int

def build_gpu_layout(
    expert_ids: torch.Tensor,
    B: int,
    E: int,
) -> GpuLayout:
    """优化避免Xp的浪费 保留下面函数用作kernel检验"""
    assert isinstance(expert_ids, torch.Tensor)
    assert expert_ids.device.type == "cuda", "expert_ids必须已在GPU上"
    assert expert_ids.dim() == 2
    assert E >= 1 and B >= 1
    T, K = expert_ids.shape
    assert K <= E, f"K={K}不能大于E={E}"
    assert T > 0 and K > 0

    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    if expert_ids.dtype != torch.int32:
        expert_ids = expert_ids.to(torch.int32)

    TK = T * K
    dev = expert_ids.device

    BLOCK_E = triton.next_power_of_2(E)
    assert BLOCK_E <= 1024, "BLOCK_E超过单block线程上限"

    # K1: 计数, 缓冲区必须是int32, 传浮点会被静默转换
    counts = torch.zeros((E,), dtype=torch.int32, device=dev)
    BLOCK_TK = min(1024, max(32, triton.next_power_of_2(TK)))
    grid_k1 = (triton.cdiv(TK, BLOCK_TK),)

    # K2: 对齐后的exclusive scan 与块到专家映射
    n_blocks_max = max_blocks(T, K, E, B)
    counts_aligned = torch.zeros((E,), dtype=torch.int32, device=dev)
    offsets = torch.zeros((E + 1,), dtype=torch.int32, device=dev)
    block_to_expert = torch.zeros((n_blocks_max,), dtype=torch.int32, device=dev)
    tk_pad = torch.zeros((1,), dtype=torch.int32, device=dev) 
    # tk_pad 由 K2a 写出, 必须等它跑完再回读; 只读这一次
    # tk = int(tk_pad.item()) 减少一次pinned D2H 增加Xp的存储浪费
    n_rows_max = max_blocks(T, K, E, B) * B # capacity

    BLOCK_K4 = min(256, triton.next_power_of_2(n_rows_max))
    grid_k4 = (triton.cdiv(T * K, BLOCK_K4), )

    perm = torch.full((n_rows_max, ), T * K, dtype=torch.int32, device=dev)
    rank = torch.zeros((E, ), dtype=torch.int32, device=dev)
    pos = torch.empty((T, K), dtype=torch.int32, device=dev)

    # perm 暂由 reference 产出: 先在CPU上算, 只做一次H2D
    # 注意必须在CPU上构造, 在GPU上会退化成每个slot一次隐式同步
    # L_ref = build_layout(expert_ids.cpu(), E, B)
    # perm = L_ref.perm.to(device=dev, dtype=torch.int32)

    with torch.cuda.device(dev):
        kernel_count[grid_k1](
            expert_ids, counts, TK,
            E=E, PAD_E=BLOCK_E, BLOCK_TK=BLOCK_TK,
        )
        kernel_scan_align_a[(1,)](
            counts, counts_aligned, offsets, tk_pad,
            E, BLOCK_SIZE=B, BLOCK_E=BLOCK_E,
        )
        kernel_scan_align_b[(n_blocks_max,)](
            offsets, tk_pad, block_to_expert,
            E, BLOCK_SIZE=B, BLOCK_E=BLOCK_E,
        )
        kernel_build_perm[grid_k4](
            # cnt 必须传未对齐的 counts: 用 counts_aligned 会让 r<cnt 的保护失效,
            # rank 没清零时就写进 padding 槽
            expert_ids, offsets, counts, tk_pad, rank,
            perm, pos, T, K, E, BLOCK_SIZE=BLOCK_K4 
        )

    layout_gpu = GpuLayout(
        counts=counts,
        counts_aligned=counts_aligned,
        offsets=offsets,
        block_to_expert=block_to_expert,
        tk_pad=tk_pad,
        perm=perm,
        pos=pos,
        block_size=B,
    )
    return layout_gpu

def organize_tokens(
    expert_ids: torch.Tensor,
    X: torch.Tensor,
    B: int,
    E: int,
) -> tuple[GpuLayout, torch.Tensor]:
    """expert_ids[T,K] + X[T,H] + B -> GpuLayout 与 Xp[capacity, H]. Xp前tk_pad有效"""
    assert isinstance(expert_ids, torch.Tensor) and isinstance(X, torch.Tensor)
    assert X.device.type == "cuda", "X必须已在GPU上"
    assert expert_ids.device == X.device, "expert_ids与X必须在同一张卡"
    assert X.dim() == 2 and expert_ids.dim() == 2
    assert expert_ids.shape[0] == X.shape[0]
    assert X.is_floating_point(), f"X必须是浮点, got {X.dtype}"

    layout_gpu = build_gpu_layout(expert_ids, B, E)

    if not X.is_contiguous():
        X = X.contiguous()

    T, K = expert_ids.shape
    H = X.shape[1]
    dev = X.device
    n_rows_max = layout_gpu.perm.shape[0]
    Xp = torch.zeros((n_rows_max, H), dtype=X.dtype, device=dev)

    BLOCK_H = min(32, triton.next_power_of_2(H))
    BLOCK_T = 1
    while BLOCK_T < 16 and BLOCK_T * BLOCK_H < 1024:
        BLOCK_T *= 2
    grid_k3 = (triton.cdiv(n_rows_max, BLOCK_T), triton.cdiv(H, BLOCK_H))

    with torch.cuda.device(dev):
        kernel_permute_rows[grid_k3](
            X, layout_gpu.perm, Xp, T, H, K,
            layout_gpu.tk_pad, BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H,
        )

    return layout_gpu, Xp
