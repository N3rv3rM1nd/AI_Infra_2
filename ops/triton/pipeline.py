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
import triton.language as tl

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

    BLOCK_E = triton.next_power_of_2(E)
    assert BLOCK_E <= 1024, "BLOCK_E超过单block线程上限"

    return build_gpu_layout_fast(expert_ids, B, E, ws=None)
    # --------------旧-----------------------------------------

    # # K1: 计数, 缓冲区必须是int32, 传浮点会被静默转换
    # counts = torch.zeros((E,), dtype=torch.int32, device=dev) # 新k1优化成empty
    # BLOCK_TK = min(1024, max(32, triton.next_power_of_2(TK)))
    # grid_k1 = (triton.cdiv(TK, BLOCK_TK),)

    # # K2: 对齐后的exclusive scan 与块到专家映射
    # n_blocks_max = max_blocks(T, K, E, B)
    # counts_aligned = torch.zeros((E,), dtype=torch.int32, device=dev) # 新k1优化成empty
    # offsets = torch.zeros((E + 1,), dtype=torch.int32, device=dev) # 新k1优化成empty
    # block_to_expert = torch.zeros((n_blocks_max,), dtype=torch.int32, device=dev)
    # tk_pad = torch.zeros((1,), dtype=torch.int32, device=dev) # 新k1优化成empty 
    # # tk_pad 由 K2a 写出, 必须等它跑完再回读; 只读这一次
    # # tk = int(tk_pad.item()) 减少一次pinned D2H 增加Xp的存储浪费
    # n_rows_max = max_blocks(T, K, E, B) * B # capacity

    # BLOCK_K4 = min(256, triton.next_power_of_2(n_rows_max))
    # grid_k4 = (triton.cdiv(T * K, BLOCK_K4), )

    # perm = torch.full((n_rows_max, ), T * K, dtype=torch.int32, device=dev)
    # rank = torch.zeros((E, ), dtype=torch.int32, device=dev) # 新k1优化成empty
    # pos = torch.empty((T, K), dtype=torch.int32, device=dev)

    # # perm 暂由 reference 产出: 先在CPU上算, 只做一次H2D
    # # 注意必须在CPU上构造, 在GPU上会退化成每个slot一次隐式同步
    # # L_ref = build_layout(expert_ids.cpu(), E, B)
    # # perm = L_ref.perm.to(device=dev, dtype=torch.int32)

    # with torch.cuda.device(dev):
    #     kernel_count[grid_k1](
    #         expert_ids, counts, TK,
    #         E=E, PAD_E=BLOCK_E, BLOCK_TK=BLOCK_TK,
    #     )
    #     kernel_scan_align_a[(1,)](
    #         counts, counts_aligned, offsets, tk_pad,
    #         E, BLOCK_SIZE=B, BLOCK_E=BLOCK_E,
    #     )
    #     kernel_scan_align_b[(n_blocks_max,)](
    #         offsets, tk_pad, block_to_expert,
    #         E, BLOCK_SIZE=B, BLOCK_E=BLOCK_E,
    #     )
    #     kernel_build_perm[grid_k4](
    #         # cnt 必须传未对齐的 counts: 用 counts_aligned 会让 r<cnt 的保护失效,
    #         # rank 没清零时就写进 padding 槽
    #         expert_ids, offsets, counts, tk_pad, rank,
    #         perm, pos, T, K, E, BLOCK_SIZE=BLOCK_K4 
    #     )

    # layout_gpu = GpuLayout(
    #     counts=counts,
    #     counts_aligned=counts_aligned,
    #     offsets=offsets,
    #     block_to_expert=block_to_expert,
    #     tk_pad=tk_pad,
    #     perm=perm,
    #     pos=pos,
    #     block_size=B,
    # )
    # return layout_gpu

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


# ----------memset优化------------
@triton.jit
def kernel_count_scan_1cta(
    e_ids_ptr,
    counts_ptr,
    c_align_ptr,
    off_ptr,
    tk_pad_ptr,
    rank_ptr,
    TK,
    E: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_TK: tl.constexpr,
):
    """
    只开一个cta融合旧kernel_count kernel_scan_align_a 并在kernel内完成rank清零(消除rank的torch.zeros)
    input: experts_ids[T, K]
    output: counts[E], counts_aligned[E], offsets[E + 1], tk_pad(offsets[E])
            写0rank
    """
    e_off = tl.arange(0, BLOCK_E)
    mask_e = e_off < E
    acc_cnt = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for base in range(0, TK, BLOCK_TK):
        offs = base + tl.arange(0, BLOCK_TK)
        m = offs < TK
        ids = tl.load(e_ids_ptr + offs, mask=m, other=-1).to(tl.int32)
        valid = m & (ids >= 0) & (ids < E)
        safe = tl.where(valid, ids, 0)
        acc_cnt += tl.histogram(safe, num_bins=BLOCK_E, mask=valid)

    c_pad = tl.cdiv(acc_cnt, BLOCK_SIZE) * BLOCK_SIZE
    c_pad = tl.where(mask_e, c_pad, 0)
    inc = tl.cumsum(c_pad, axis=0)
    exc = inc - c_pad
    tk_pad = tl.sum(c_pad, axis=0)

    tl.store(counts_ptr + e_off, acc_cnt, mask=mask_e)
    tl.store(c_align_ptr + e_off, c_pad, mask=mask_e)
    tl.store(off_ptr + e_off, exc, mask=mask_e)
    tl.store(off_ptr + E, tk_pad)
    tl.store(tk_pad_ptr, tk_pad)
    tl.store(rank_ptr + e_off, 0, mask=mask_e)


@triton.jit
def kernel_map_and_pad_perm(
    off_ptr,
    counts_ptr,
    tk_pad_ptr,
    TK,
    map_ptr,
    perm_ptr,
    E,
    BLOCK_SIZE: tl.constexpr,
    PAD_B: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """
    融合kernel_scan_align_b算子 并完成b_2_e和perm空槽位填充 优化block_to_expert成empty初始化
    input: counts[E] tk_pad[1] offsets[E + 1] perm[n_rows_max]
    output: block_to_expert[n_max_blocks]
    n_max_blocks = n_rows_max // BLOCK_SIZE
    """
    b = tl.program_id(0)
    pos0 = b * BLOCK_SIZE
    tk_pad = tl.load(tk_pad_ptr)
    if pos0 >= tk_pad:
        tl.store(map_ptr + b, 0)
        return

    e_off = tl.arange(0, BLOCK_E)
    mask_e = e_off < E
    bound = tl.load(off_ptr + 1 + e_off, mask=mask_e, other=0)  # 每个experts最后一个token在perm中索引
    e = tl.sum(((bound <= pos0) & mask_e).to(tl.int32), axis=0)
    tl.store(map_ptr + b, e)

    off_e = tl.load(off_ptr + e)
    cnt_e = tl.load(counts_ptr + e)
    local_r = tl.arange(0, PAD_B)
    rows = pos0 + local_r
    is_pad = (local_r < BLOCK_SIZE) & ((rows - off_e) >= cnt_e)
    tl.store(perm_ptr + rows, TK, mask=is_pad)


class StaticLayoutWorkspace:
    """维护一块1D int32的GPU常驻buffer self._buf
    先分配empty空间 再返回视图
    (counts, counts_aligned, offsets, tk_pad,
    rank, block_to_expert, perm, pos_flat)
    """

    def __init__(self) -> None:
        self._buf: torch.Tensor | None = None

    def slice_buffers(
        self, dev: torch.device, E: int, n_blocks_max: int, n_rows_max: int, TK: int
    ) -> tuple[torch.Tensor, ...]:
        """若未分配 按最大空间分配"""
        needed = E + E + (E + 1) + 1 + E + n_blocks_max + n_rows_max + TK
        if self._buf is None or self._buf.device != dev or self._buf.numel() < needed:
            cap = max(needed, 65536)
            self._buf = torch.empty((cap,), dtype=torch.int32, device=dev)
        b = self._buf
        i = 0
        counts = b[i : i + E]; i += E
        counts_aligned = b[i : i + E]; i += E
        offsets = b[i : i + E + 1]; i += E + 1
        tk_pad = b[i : i + 1]; i += 1
        rank = b[i : i + E]; i += E
        block_to_expert = b[i : i + n_blocks_max]; i += n_blocks_max
        perm = b[i : i + n_rows_max]; i += n_rows_max
        pos = b[i : i + TK]; i += TK
        return counts, counts_aligned, offsets, tk_pad, rank, block_to_expert, perm, pos


def build_gpu_layout_fast(
    expert_ids: torch.Tensor,
    B: int,
    E: int,
    ws: StaticLayoutWorkspace | None = None,
) -> GpuLayout:
    """memset优化后的gpulayout搭建 复用原函数的判断 在原函数中调用该函数"""
    T, K = expert_ids.shape
    if not expert_ids.is_contiguous():
        expert_ids = expert_ids.contiguous()
    if expert_ids.dtype != torch.int32:
        expert_ids = expert_ids.to(torch.int32)

    TK = T * K
    dev = expert_ids.device
    BLOCK_E = triton.next_power_of_2(E)
    n_blocks_max = max_blocks(T, K, E, B)
    n_rows_max = n_blocks_max * B

    if ws is not None:
        counts, counts_aligned, offsets, tk_pad, rank, block_to_expert, perm, pos_flat = (
            ws.slice_buffers(dev, E, n_blocks_max, n_rows_max, TK)
        )
        pos = pos_flat.view(T, K)
    else:
        counts = torch.empty((E,), dtype=torch.int32, device=dev)
        counts_aligned = torch.empty((E,), dtype=torch.int32, device=dev)
        offsets = torch.empty((E + 1,), dtype=torch.int32, device=dev)
        tk_pad = torch.empty((1,), dtype=torch.int32, device=dev)
        rank = torch.empty((E,), dtype=torch.int32, device=dev)
        block_to_expert = torch.empty((n_blocks_max,), dtype=torch.int32, device=dev)
        perm = torch.empty((n_rows_max,), dtype=torch.int32, device=dev)
        pos = torch.empty((T, K), dtype=torch.int32, device=dev)

    BLOCK_TK = min(2048, max(32, triton.next_power_of_2(TK)))
    PAD_B = max(16, triton.next_power_of_2(B))
    BLOCK_K4 = min(256, max(32, triton.next_power_of_2(TK)))

    with torch.cuda.device(dev):
        kernel_count_scan_1cta[(1,)](
            expert_ids, counts, counts_aligned, offsets, tk_pad, rank,
            TK, E=E, BLOCK_SIZE=B, BLOCK_E=BLOCK_E, BLOCK_TK=BLOCK_TK,
            num_warps=4 if BLOCK_TK <= 512 else 8,
        )
        kernel_map_and_pad_perm[(n_blocks_max,)](
            offsets, counts, tk_pad, TK, block_to_expert, perm,
            E, BLOCK_SIZE=B, PAD_B=PAD_B, BLOCK_E=BLOCK_E,
            num_warps=1 if PAD_B <= 32 else 2,
        )
        kernel_build_perm[(triton.cdiv(TK, BLOCK_K4),)](
            expert_ids, offsets, counts, tk_pad, rank,
            perm, pos, T, K, E, BLOCK_SIZE=BLOCK_K4,
        )
    return GpuLayout(
        counts=counts,
        counts_aligned=counts_aligned,
        offsets=offsets,
        block_to_expert=block_to_expert,
        tk_pad=tk_pad,
        perm=perm,
        pos=pos,
        block_size=B,
    )
