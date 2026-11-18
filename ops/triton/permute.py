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
    T, H, K, tk_pad,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """input: X[T, H] perm[tk_pad] output: Xp[tk_pad, H]"""
    tk_rows_block = tl.program_id(0)
    h_cols_block = tl.program_id(1)

    tk_rows = tk_rows_block * BLOCK_T + tl.arange(0, BLOCK_T)
    h_cols = h_cols_block * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_tk = tk_rows < tk_pad
    mask_h = h_cols < H

    idx_tk = tl.load(perm_ptr + tk_rows, mask=mask_tk, other=-1)
    idx_tk_safe = tl.maximum(0, idx_tk)  # clamp 掉 -1，避免地址算术跑出范围
    idx_t = idx_tk_safe // K
    valid = mask_tk & (idx_tk < T * K) & (idx_tk >= 0)

    Xp = tl.load(
        x_ptr + idx_t[:, None] * H + h_cols,
        mask=valid[:, None] & mask_h[None, :],
        other=0.0,
    )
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
) -> torch.Tensor:
    assert isinstance(x, torch.Tensor), "x isn't Tensor"
    assert x.dim() == 2, "x must be [T][H]"

    if not x.is_contiguous():
        x = x.contiguous()

    if not isinstance(perm, torch.Tensor):
        perm = torch.as_tensor(perm, dtype=torch.int32, device=x.device)
    else:
        if perm.dtype not in (torch.int32,):
            perm = perm.to(torch.int32)
        perm = perm.to(x.device)
        if not perm.is_contiguous():
            perm = perm.contiguous()

    assert perm.dim() == 1, f"perm must be 1D tensor, got {perm.dim()}D"
    T, H = x.shape
    tk_pad = perm.shape[0]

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
    kernel_permute_rows[grid](
        x, perm, out,
        T, H, K, tk_pad, block_TK, block_H,
    )
    return out
