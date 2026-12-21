"""K2: 对齐后的exclusive scan 与块到专家映射.

input counts[E] + block_size -> counts_aligned[E], offsets[E+1], block_to_expert[ceil(capacity/B)], tk_pad[1]
全部device常驻, 不做D2H. T与K只用于估算out_map的上界, 必须与产生counts的输入一致.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def kernel_scan_align_a(
    c_ptr, c_align_ptr, off_ptr, tk_pad_ptr, E,
    BLOCK_SIZE: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """counts[E] -> counts_aligned[E], offsets[E+1], tk_pad[1]"""
    E_off = tl.arange(0, BLOCK_E)
    mask_E = E_off < E
    c = tl.load(c_ptr + E_off, mask=mask_E, other=0)
    c_pad = tl.cdiv(c, BLOCK_SIZE) * BLOCK_SIZE
    inc = tl.cumsum(c_pad, axis=0)
    exc = inc - c_pad
    tk_pad = tl.sum(c_pad, axis=0)

    tl.store(c_align_ptr + E_off, c_pad, mask=mask_E)
    tl.store(off_ptr + E_off, exc, mask=mask_E)
    tl.store(off_ptr + E, tk_pad)
    tl.store(tk_pad_ptr, tk_pad)


@triton.jit
def kernel_scan_align_b(
    off_ptr, tk_pad_ptr, map_ptr, E,
    BLOCK_SIZE: tl.constexpr, BLOCK_E: tl.constexpr,
):
    """offsets[E+1] + tk_pad -> block_to_expert[b]"""
    b = tl.program_id(0)
    pos = b * BLOCK_SIZE
    tk_pad = tl.load(tk_pad_ptr)
    if tk_pad <= pos:
        return 
    
    E_off = tl.arange(0, BLOCK_E)
    mask_E = E_off < E
    # 之前统计offsets[0..E-1]再过滤off>0, 首位空专家会漏算一位
    bound = tl.load(off_ptr + 1 + E_off, mask=mask_E, other=0)
    

    
    if pos < tk_pad:
        # 之前漏了mask_E, 补齐lane的other=0会被当成边界计入, 结果整体加1
        e = tl.sum(((bound <= pos) & mask_E).to(tl.int32), axis=0)
        tl.store(map_ptr + b, e)

def scan_align_b(offsets: torch.Tensor, tk_pad: torch.Tensor, block_size: int, M_cap: int,
                 block_to_expert: torch.Tensor | None = None):
    """offsets[E+1] + tk_pad -> block_to_expert[b] 服务于GroupedMMFunctionForward"""
    assert isinstance(offsets, torch.Tensor) and isinstance(tk_pad, torch.Tensor)
    assert offsets.is_cuda and offsets.device == tk_pad.device

    if not offsets.is_contiguous():
        offsets = offsets.contiguous()

    E = offsets.shape[0] - 1
    assert M_cap % block_size == 0 # tk_padassert导致d2h
    n_max_blocks = M_cap // block_size
    if block_to_expert is None:
        block_to_expert = torch.empty(n_max_blocks, dtype=torch.int32, device=offsets.device)
    else: 
        assert block_to_expert.device == offsets.device
        assert block_to_expert.dtype in (torch.int32, torch.int64)
        assert block_to_expert.dim() == 1 and block_to_expert.shape[0] >= n_max_blocks
        assert block_to_expert.is_contiguous() # 输出buffer应该直接断言而不是隐藏bug
        # 调用方手中的block_to_expert仍然是原样 ！！！

    BLOCK_E = triton.next_power_of_2(E)
    kernel_scan_align_b[(triton.cdiv(M_cap, block_size),)](
        offsets, tk_pad, block_to_expert, E, 
        BLOCK_SIZE=block_size, BLOCK_E=BLOCK_E
    )
    return block_to_expert
    

def make_tensor(
    size: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    name: str,
    tar: torch.Tensor | None = None,
) -> torch.Tensor:
    if tar is None:
        return torch.zeros(size, dtype=dtype, device=device)

    assert tar.dtype == dtype, f"{name} has the wrong dtype"
    # 之前直接比torch.device对象, cuda与cuda:0恒不相等, 合法buffer也会被挡
    assert tar.device.type == device.type, f"{name} has the wrong device type"
    if device.index is not None:
        assert tar.device.index == device.index, f"{name} has the wrong device index"
    assert tuple(tar.shape) == tuple(size), f"{name} has the wrong shape"
    # 之前不清零, out_map尾部靠"没写过就是0", 传脏buffer会被误读成专家0
    tar.zero_()
    return tar


def max_blocks(T: int, K: int, E: int, block_size: int) -> int:
    """out_map的长度上界: tk_pad不会超过TK加E乘B减1, 再按块取整.

    调用方预分配buffer时用这个函数, 避免自己复制一遍capacity公式.
    """
    '''
    1219: 在小T场景下Eactive < E 造成大量空间浪费 导致多个空grid发射kernel
    '''
    E_active = min(E, T * K)
    capacity = T * K + E_active * (block_size - 1)
    return triton.cdiv(capacity, block_size)


def scan_align(
    counts: torch.Tensor,
    block_size: int,
    T: int,
    K: int,
    out_off: torch.Tensor | None = None,
    out_c_aligned: torch.Tensor | None = None,
    out_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """counts[E] -> counts_aligned[E], offsets[E+1], block_to_expert, tk_pad.

    返回顺序固定为counts_aligned, offsets, block_to_expert, tk_pad.
    block_to_expert的前tk_pad除以B项有效, 其余是上界预留.
    """
    assert isinstance(counts, torch.Tensor), "counts must be a torch.Tensor"
    # 之前不检查设备, CPU张量会在launch时报pointer cannot be accessed
    assert counts.is_cuda, "counts必须已在GPU上, 这里不做静默搬运"
    assert counts.dim() == 1, f"expected counts dim is 1, got {counts.dim()}D"
    assert T > 0 and K > 0 and block_size > 0, "T, K, block_size must be positive"

    if not counts.is_contiguous():
        counts = counts.contiguous()
    if counts.dtype != torch.int32:
        counts = counts.to(torch.int32)

    E = counts.shape[0]
    BLOCK_E = triton.next_power_of_2(E)
    # 1024是单block的线程上限, 不是sm数量
    assert BLOCK_E <= 1024, "BLOCK_E超过单block线程上限, 需要跨block的scan方案"

    # 之前用triton driver的活动设备, 与counts可能不是同一张卡
    dev = counts.device

    # 之前按capacity行分配却按块号写, 浪费B倍且长度与参考对不上
    n_blocks_max = max_blocks(T, K, E, block_size)

    out_off = make_tensor((E + 1,), torch.int32, dev, "out_off", out_off)
    out_c_aligned = make_tensor((E,), torch.int32, dev, "out_c_aligned", out_c_aligned)
    out_map = make_tensor((n_blocks_max,), torch.int32, dev, "out_map", out_map)

    # 之前把python int当指针传, 报cannot store to non-pointer
    tk_pad = torch.zeros((1,), dtype=torch.int32, device=dev)

    with torch.cuda.device(dev):
        kernel_scan_align_a[(1,)](
            counts, out_c_aligned, out_off, tk_pad,
            E, BLOCK_SIZE=block_size, BLOCK_E=BLOCK_E,
        )
        kernel_scan_align_b[(n_blocks_max,)](
            out_off, tk_pad, out_map,
            E, BLOCK_SIZE=block_size, BLOCK_E=BLOCK_E,
        )

    return out_c_aligned, out_off, out_map, tk_pad
