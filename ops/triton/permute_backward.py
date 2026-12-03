"""
forward: X[T, H] -> Xp[tk_pad, H] -> MLPExperts -> Zp[tk_pad, H]
backward: dX[T, H] <- dXp[tk_pad, H]
"""
import torch
import triton
import triton.language as tl

@triton.jit
def kernel_permute_backward(dXp_ptr, pos_ptr, dX_ptr,
                            tk_pad, T, H,
                            BLOCK_T: tl.constexpr, 
                            BLOCK_H: tl.constexpr,
                            K: tl.constexpr):
    """
    input: dXp[tk_pad, H] pos[T, K]
    output: dX[T, H]
    perm给出了归约顺序 K维度涉及归约 grid维度沿T和H展开
    """
    b_t = tl.program_id(0)
    b_h = tl.program_id(1)
    t_idx = b_t * BLOCK_T + tl.arange(0, BLOCK_T)
    h_idx = b_h * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_t = t_idx < T
    mask_h = h_idx < H

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for j in tl.static_range(0, K):
        pos_tj = tl.load(pos_ptr + t_idx * K + j, 
                         mask=mask_t, other=0) # [BT] VS [BT, 1] 下面的pos_tj升维操作会重复操作
        mask_pos = mask_t & (pos_tj >= 0) & (pos_tj < tk_pad)
        acc += tl.load(dXp_ptr + pos_tj[:, None] * H + h_idx[None, :], 
                       mask=mask_h[None, :] & mask_pos[:, None], other=0.0).to(tl.float32)
    acc = acc.to(dX_ptr.dtype.element_ty)
    tl.store(dX_ptr + t_idx[:, None] * H + h_idx[None, :], acc, 
             mask=mask_t[:, None] & mask_h[None, :])

def permute_backward(dXp: torch.Tensor, pos: torch.Tensor,
                     dX: torch.Tensor | None = None, block_h: int | None = None,
                     block_t: int | None = None, num_warps: int | None = None):
    """"""
    assert isinstance(dXp, torch.Tensor) and isinstance(pos, torch.Tensor)
    assert dXp.dim() == 2 and pos.dim() == 2
    assert pos.dtype in (torch.int32, torch.int64)
    assert dXp.dtype in (torch.float32, torch.bfloat16)

    tk_pad, H = dXp.shape
    T, K = pos.shape

    if T == 0 or H == 0:
        return torch.zeros((T, H), dtype=dXp.dtype, device=dXp.device)

    assert dXp.is_contiguous() and pos.is_contiguous()
    assert dXp.device == pos.device

    if dX is None:
        dX = torch.empty((T, H), dtype=dXp.dtype, device=dXp.device)
        # dX [T, H] 而非 [tk_pad, H]
    else:
        assert dX.shape == (T, H)
        assert dX.device == dXp.device
        assert dX.dtype == dXp.dtype and dX.is_contiguous

    if block_h is None:
        block_h = min(256, triton.next_power_of_2(H))
    else:
        assert block_h <= 256
    if block_t is None:
        block_t = min(32, int(1024 // block_h))
    # CompilationError: arange's arguments must be of type tl.constexpr
    # 要求变量必须是int 浮点数没法分配
    if num_warps is None:
        num_warps = 4

    grid = (
        triton.cdiv(T, block_t),
        triton.cdiv(H, block_h),
    )    
    kernel_permute_backward[grid](
        dXp, pos, dX, tk_pad,
        T, H, BLOCK_T=block_t, BLOCK_H=block_h, 
        K=K, num_warps=num_warps
    ) # TypeError: dynamic_func() missing 1 required positional argument: 'K'
    return dX