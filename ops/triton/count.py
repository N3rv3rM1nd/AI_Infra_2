"""K1: 按块histogram加全局atomic_add得到每个专家的slot计数.

输入expert_ids[T,K], 扁平视为TK个slot; 输出counts[E]int32, 总和等于TK.
num_bins与BLOCK_TK必须是编译期常量; counts必须由host置零.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def kernel_count(
    e_ids_ptr,
    out_ptr,
    TK,
    E: tl.constexpr,
    PAD_E: tl.constexpr,
    BLOCK_TK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_TK + tl.arange(0, BLOCK_TK)

    # 历史bug3: 掩码曾经造了二维.
    # 错误写法: mask_K[None, :] & mask_T[:, None]
    # 原因: e_ids_ptr加offs是一维地址, 二维掩码形状对不上.
    # 另外K_cols小于K恒真, 这段取模本身没有意义.
    mask = offs < TK

    # 历史bug4: other曾经写成E.
    # 错误写法: tl.load(e_ids_ptr + offs, mask=mask, other=E)
    # 原因: other会成为bin号参与直方图, 而合法bin只有0到E-1.
    # 现在other写0, 并把mask交给histogram做逐元素排除.
    ids = tl.load(e_ids_ptr + offs, mask=mask, other=0).to(tl.int32)

    # 历史bug1: num_bins曾经直接写E, 编译失败.
    # 错误写法: tl.histogram(ids, num_bins=E)
    # 原因: tl.histogram要求num_bins是2的幂, E等于3/5/6/7全部失败,
    # fixture的E等于3就会踩到. 现在按PAD_E建直方图, 只累加前E个bin.
    valid = mask & (ids >= 0) & (ids < E) # 越界错误导致cudaErrorIllegalAddress
    safe_ids = tl.where(valid, ids, 0)
    hist = tl.histogram(safe_ids, num_bins=PAD_E, mask=valid)
    bins = tl.arange(0, PAD_E)

    # 历史bug2: 指针曾经写成标量.
    # 错误写法: tl.atomic_add(out_ptr, hist)
    # 原因: 标量指针配向量值, 所有bin会累加到counts[0], 或者直接编译失败.
    # 正确做法: out_ptr加bins构成指针向量, 再用mask截掉补齐的bin.
    tl.atomic_add(out_ptr + bins, hist, mask=bins < E)


def count_experts(
    e_ids: torch.Tensor,
    E: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """expert_ids[T,K]转counts[E]int32, device常驻."""
    assert isinstance(e_ids, torch.Tensor), "e_ids must be a torch.Tensor"
    assert e_ids.dim() == 2, f"e_ids must be [T][K], got {e_ids.dim()}D"
    T, K = e_ids.shape
    assert 1 <= E, f"E must be >= 1, got {E}"

    # 历史bug7: 曾经写K < E, 把K等于E这种合法配置挡在门外.
    # 错误写法: assert K < E
    assert K <= E, f"K ({K}) must be <= E ({E})"
    assert T * K < 2**31, "TK overflows int32 offset"

    if not e_ids.is_contiguous():
        e_ids = e_ids.contiguous()
    if e_ids.dtype not in (torch.int32, torch.int64):
        e_ids = e_ids.to(torch.int32)

    TK = T * K

    # 历史bug5: out曾经用empty, 原子累加从垃圾值开始, 第二次调用结果翻倍.
    # 错误写法: out = torch.empty((E), dtype=e_ids.dtype, device=e_ids.device)
    # 历史bug6: dtype曾经跟着输入走, int64输入会让counts变成int64, 违反int32契约.
    if out is None:
        out = torch.zeros((E,), dtype=torch.int32, device=e_ids.device)
    else:
        assert out.shape == (E,), f"out must be [{E}], got {tuple(out.shape)}"
        assert out.dtype == torch.int32, f"out must be int32, got {out.dtype}"
        assert out.device == e_ids.device, "out must be on the same device as e_ids"
        out.zero_()

    if TK == 0:
        return out

    BLOCK_TK = min(1024, max(32, triton.next_power_of_2(TK)))
    grid = (triton.cdiv(TK, BLOCK_TK),)
    kernel_count[grid](
        e_ids, out, TK,
        E=E, PAD_E=triton.next_power_of_2(E), BLOCK_TK=BLOCK_TK,
    )

    return out
