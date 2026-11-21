"""Triton 数据组织路径: counts -> 对齐scan -> 按专家重排行.

expert_ids[T,K] + X[T,H] + B
  -> K1 counts[E]
  -> K2a counts_aligned, offsets, tk_pad
  -> K2b block_to_expert
  -> K3 Xp[tk_pad, H]

TODO: perm 暂由 reference 在 CPU 上产出并拷到 device, 下一步换成 build_perm kernel.

D2H 现状: 窗口内 2 次.
  1 次 Pageable, 来自 reference 兜底的 expert_ids.cpu();
  1 次 Pinned,   来自 tk_pad 回读以确定 grid.
清零路径: perm 由 build_perm kernel 产出后, 第一次消失;
           grid 改为上界启动加 device 守卫后, 第二次消失.
"""


from dataclasses import dataclass

import torch
import triton

from ops.triton.build_perm import kernel_build_perm
from ops.triton.count import kernel_count
from ops.triton.permute import kernel_permute_rows
from ops.triton.scan_align import kernel_scan_align_a, kernel_scan_align_b, max_blocks
from reference.layout_padded import build_layout


@dataclass
class GpuLayout:
    counts: torch.Tensor          # [E] int32
    counts_aligned: torch.Tensor  # [E] int32
    offsets: torch.Tensor         # [E+1] int32
    block_to_expert: torch.Tensor # [块数上界] int32, 前 tk_pad//B 项有效
    tk_pad: torch.Tensor          # [1] int32
    perm: torch.Tensor            # [tk_pad] int32, 过渡期由 reference 产出
    block_size: int


def organize_tokens(
    expert_ids: torch.Tensor,
    X: torch.Tensor,
    B: int,
    E: int,
) -> tuple[GpuLayout, torch.Tensor]:
    """expert_ids[T,K] + X[T,H] + B -> GpuLayout 与 Xp[capacity, H]. Xp前tk_pad有效"""
    # 入口只做接口级检查, 数值正确性交给测试
    assert isinstance(expert_ids, torch.Tensor) and isinstance(X, torch.Tensor)
    assert expert_ids.device.type == "cuda", "expert_ids必须已在GPU上"
    assert X.device.type == "cuda", "X必须已在GPU上"
    assert expert_ids.device == X.device, "expert_ids与X必须在同一张卡"
    assert expert_ids.dim() == 2 and X.dim() == 2
    assert expert_ids.shape[0] == X.shape[0]
    assert X.is_floating_point(), f"X必须是浮点, got {X.dtype}"
    assert E >= 1 and B >= 1
    T, K = expert_ids.shape
    assert K <= E, f"K={K}不能大于E={E}"
    assert T > 0 and K > 0

    if not X.is_contiguous():
        X = X.contiguous()
    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    if expert_ids.dtype != torch.int32:
        expert_ids = expert_ids.to(torch.int32)

    H = X.shape[1]
    TK = T * K
    dev = X.device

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
    Xp = torch.zeros((n_rows_max, H), dtype=X.dtype, device=dev)

    # perm 暂由 reference 产出: 先在CPU上算, 只做一次H2D
    # 注意必须在CPU上构造, 在GPU上会退化成每个slot一次隐式同步
    # L_ref = build_layout(expert_ids.cpu(), E, B)
    # perm = L_ref.perm.to(device=dev, dtype=torch.int32)

    BLOCK_H = min(32, triton.next_power_of_2(H))
    BLOCK_T = 1
    while BLOCK_T < 16 and BLOCK_T * BLOCK_H < 1024:
        BLOCK_T *= 2
    grid_k3 = (triton.cdiv(n_rows_max, BLOCK_T), triton.cdiv(H, BLOCK_H))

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
            expert_ids, offsets, counts_aligned, tk_pad, rank,
            perm, pos, T, K, BLOCK_SIZE=BLOCK_K4 
        )
        kernel_permute_rows[grid_k3](
            X, perm, Xp, T, H, K,
            tk_pad, BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, 
            # 这里传入不应该用上界，仍然传入tk_pad指针，不会造成D2H
        )

    layout_gpu = GpuLayout(
        counts=counts,
        counts_aligned=counts_aligned,
        offsets=offsets,
        block_to_expert=block_to_expert,
        tk_pad=tk_pad,
        perm=perm,
        block_size=B,
    )
    return layout_gpu, Xp
