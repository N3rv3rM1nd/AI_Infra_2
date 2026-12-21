import triton 
import torch
import triton.language as tl

@triton.jit
def kernel_build_perm(
    e_ids_ptr, off_ptr, cnt_ptr, tk_pad_ptr, rank_ptr,
    perm_ptr, pos_ptr, T, K, E, BLOCK_SIZE: tl.constexpr
):
    """
    input: e_ids[TK](扁平) off[E+1] cnt[E] tk_pad[1] rank[E](workspace 调用前清零) BLOCK
    output: perm[n_rows_max] pos[TK](扁平)
    """
    b = tl.program_id(0)  # 沿着TK扁平维度展开比较有必要? per-slot数据流和per-expert数据流
    lane = tl.arange(0, BLOCK_SIZE)
    # e_off = tl.arange(0, E)
    # e_off_E = tl.arange(0, E + 1) expert维的向量只是起字典作用

    tk_pad = tl.load(tk_pad_ptr)
    tk_idx = (b * BLOCK_SIZE + lane)
    mask_tk = tk_idx < T * K # 上界应该是T*K而非tk_pad

    # 专家id检查避免非法id(-1) 实际mask不会让无效地址写进专家0的数据
    e_ids = tl.load(e_ids_ptr + tk_idx, mask=mask_tk, other=0)
    valid_e = mask_tk & (e_ids >= 0) & (e_ids < E)
    e_safe = tl.where(valid_e, e_ids, 0)

    off = tl.load(off_ptr + e_safe, mask=valid_e, other=0) # 每个expert起始位置
    cnt = tl.load(cnt_ptr + e_safe, mask=valid_e, other=0)
    r = tl.atomic_add(rank_ptr + e_safe, 1, mask=valid_e) # 每个expert内的偏移
    # Read-Modify-Write 获得旧索引 再加一 串行化进行
    # 原子加法操作避免rank重复写或者覆盖写
    # 之前写成 (r + off) < tk_pad 时漏了外层括号: & 比 < 优先级高,
    # 实际被解析成 ((mask_tk & (r < cnt)) & (r + off)) < tk_pad, 恒为True
    write_ok = mask_tk & (r < cnt) & ((r + off) < tk_pad) # 多一个写越界保护 
    # &运算优先级比<高

    tl.store(perm_ptr + r + off, tk_idx, mask=write_ok)
    pos_val = tl.where(write_ok, r + off, -1) # 无效槽的pos写入-1 下游combine直接跳过
    tl.store(pos_ptr + tk_idx, pos_val, mask=mask_tk) # 上游改用empty初始化pos 下游应该保证每个位置都写入正确的值

def build_perm(e_ids: torch.Tensor, off: torch.Tensor, cnt: torch.Tensor, 
               tk_pad: torch.Tensor, n_rows_max: int, perm: torch.Tensor | None = None, 
               pos: torch.Tensor | None = None
               ):
    """
    input: e_ids[T][K] off[E+1] cnt[E] tk_pad[1]
    output: perm[n_rows_max] pos[T][K]
    """
    assert (isinstance(e_ids, torch.Tensor) and isinstance(off, torch.Tensor) 
            and isinstance(cnt, torch.Tensor) and isinstance(tk_pad, torch.Tensor)), \
        "四个输入都必须是torch.Tensor"
    assert e_ids.dtype == off.dtype == cnt.dtype == tk_pad.dtype == torch.int32, \
        f"dtype必须全为int32, 实际 e_ids={e_ids.dtype} off={off.dtype} cnt={cnt.dtype} tk_pad={tk_pad.dtype}"
    # 之前写成 device == "cuda", 与torch.device比较恒为False
    assert (e_ids.device.type == "cuda" and off.device.type == "cuda"
            and cnt.device.type == "cuda" and tk_pad.device.type == "cuda"), \
        "四个输入都必须已经在GPU上"
    
    e_ids = check_contiguous(e_ids)
    off = check_contiguous(off)
    cnt = check_contiguous(cnt)
    T, K = e_ids.shape
    E = cnt.shape[0]
    if perm is None:
        # 之前写成 torch.full(n_rows_max, ...), size必须是tuple
        perm = torch.full((n_rows_max,), T * K, dtype=torch.int32, device=e_ids.device)
        # 哨兵值是TK
    else:
        assert perm.numel() == n_rows_max, "perm维度不是预分配capacity"
        assert perm.dtype == torch.int32 and perm.device == e_ids.device
    if pos is None:
        pos = torch.empty((T, K), dtype=torch.int32, device=e_ids.device)
        # 0初始化和第0行语义冲突
    else:
        assert pos.shape == (T, K)
    
    rank = torch.zeros(E, dtype=torch.int32, device=e_ids.device)

    BLOCK_SIZE = min(256, triton.next_power_of_2(n_rows_max))
    kernel_build_perm[(triton.cdiv(T * K, BLOCK_SIZE), )](
        e_ids, off, cnt, tk_pad, rank,
        perm, pos, T, K, E, BLOCK_SIZE=BLOCK_SIZE
    )
    return perm, pos

def check_contiguous(tar: torch.Tensor):
    return tar.contiguous() if not tar.is_contiguous() else tar