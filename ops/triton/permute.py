"""K3: permute rows by `perm` (gather + zero padding rows).

X[T, H] + perm[tk_pad] -> Xp[tk_pad, H]

约定：perm[p] 是 slot s = t*K + j；s >= T*K 表示 padding 行，输出必须为 0。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def kernel_permute_rows(
    x_ptr,
    perm_ptr,
    out_ptr,
    T, H, K, tk_pad_ptr,   # 为了优化D2H时间导致这里传入的Capacity被截断 导致数据污染没有达到数据稳定性
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """input: X[T, H] perm[tk_pad] output: Xp[tk_pad, H]
    !!! BLOCK_T means BLOCK_TK !!!"""
    tk_rows_block = tl.program_id(0)
    h_cols_block = tl.program_id(1)
    tk_pad = tl.load(tk_pad_ptr)

    # 历史bug1: tl.arange曾经写成单参, Triton3.7把单参当start, 报arange missing end.
    # 错误写法: tl.arange(BLOCK_T) 和 tl.arange(BLOCK_H)
    tk_rows = tk_rows_block * BLOCK_T + tl.arange(0, BLOCK_T)
    h_cols = h_cols_block * BLOCK_H + tl.arange(0, BLOCK_H)

    # 历史bug5: kernel曾经没有tk_pad参数, 用T*K当行上界, 结构上写不到padding行.
    # 错误写法: mask_tk = tk_rows < T * K
    mask_tk = tk_rows < tk_pad # 优化D2H的时候这里变成了所有上界行都有效
    mask_h = h_cols < H

    # 历史bug2: perm的mask曾经传了索引张量.
    # 错误写法: tl.load(perm_ptr + tk_rows, mask=tk_rows, other=-1)
    # 原因: mask必须是布尔, 传索引值会让每个block的第0行被误判.
    idx_tk = tl.load(perm_ptr + tk_rows, mask=mask_tk, other=-1)
    idx_tk_safe = tl.maximum(0, idx_tk)  # clamp掉-1, 避免地址算术跑出范围
    idx_t = idx_tk_safe // K

    # 历史bug3: valid里曾经写成idx_tk > 0, 漏掉slot0, 也就是每个token的第一条分配.
    # 错误写法: valid = mask_tk & (idx_tk < T * K) & (idx_tk > 0)
    valid = mask_tk & (idx_tk < T * K) & (idx_tk >= 0)

    Xp = tl.load(
        x_ptr + idx_t[:, None] * H + h_cols,
        mask=valid[:, None] & mask_h[None, :],
        other=0.0, # 优化D2H的时候这里没有实现tk_pad以上被正确0初始化，旧的值仍然保留
    )

    # 历史bug4: store的mask曾经用valid, padding行永远不写.
    # 错误写法: mask=valid[:, None] & mask_h[None, :]
    # 原因: out来自empty, 不写就留垃圾值; padding行要写0, 不是跳过.
    tl.store(
        out_ptr + tk_rows[:, None] * H + h_cols,
        Xp,
        mask=mask_tk[:, None] & mask_h[None, :],
    )


def permute_rows(
    x: torch.Tensor,
    perm: torch.Tensor,
    K: int,
    out: torch.Tensor | None = None,
    tk_pad_tensor: torch.Tensor | None = None
) -> torch.Tensor:
    """为了适配接入vllm中mode=full的设计 
    这里应该消除最后的h2d 改成传入tk_padtensor 同时常量tensor从shape构建"""
    assert isinstance(x, torch.Tensor), "x isn't Tensor"
    assert x.dim() == 2, "x must be [T][H]"

    if not x.is_contiguous():
        x = x.contiguous()

    if not isinstance(perm, torch.Tensor):
        # 历史bug7: 拼写错误, 曾经写成torch.as_torch, 那个函数不存在.
        perm = torch.as_tensor(perm, dtype=torch.int32, device=x.device)
    else:
        if perm.dtype not in (torch.int32,):
            perm = perm.to(torch.int32)
        perm = perm.to(x.device)
        if not perm.is_contiguous():
            perm = perm.contiguous()

    assert perm.dim() == 1, f"perm must be 1D tensor, got {perm.dim()}D"
    T, H = x.shape

    # 历史bug6: tk_pad曾经写成perm.shape, 那是torch.Size不是int.
    # 错误写法: tk_pad = perm.shape
    # 后果: torch.empty与triton.cdiv拿到容器的元组, 直接TypeError.
    tk_pad = perm.shape[0]

    # 历史bug8: T等于0时返回形状曾经写成T,H, 应该是tk_pad,H, 输出形状由perm决定.
    if T == 0 or H == 0:
        return torch.empty((tk_pad, H), dtype=x.dtype, device=x.device)

    if out is None:
        out = torch.empty((tk_pad, H), dtype=x.dtype, device=x.device)
    else:
        assert out.shape == (tk_pad, H), "out must be [tk_pad][H]"
        assert out.device == x.device, "out must be on the same device with x"
        assert out.dtype == x.dtype, "out must be the same dtype with x"

    block_H = min(256, triton.next_power_of_2(H))
    block_TK = 1
    while block_TK < 16 and block_TK * block_H < 1024:
        block_TK *= 2

    grid = (
        triton.cdiv(tk_pad, block_TK),
        triton.cdiv(H, block_H),
    )
    if tk_pad_tensor is None:
        tk_pad_t = torch.tensor([tk_pad], dtype=torch.int32, device=x.device)
    else:
        assert isinstance(tk_pad_tensor, torch.Tensor)
        assert tk_pad_tensor.device == x.device and tk_pad_tensor.numel() == 1
        assert tk_pad_tensor.dtype == torch.int32
        tk_pad_t = tk_pad_tensor
    kernel_permute_rows[grid](
        x, perm, out,
        T, H, K, tk_pad_t, block_TK, block_H,
    )
    return out
