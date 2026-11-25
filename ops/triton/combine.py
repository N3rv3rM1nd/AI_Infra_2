"""combine_tokens(Zp[tk_pad, H], pos[T, K], a[T, K]) -> Y[T, H]"""
import triton
import torch
import triton.language as tl

@triton.jit
def kernel_combine_tokens_v2(
    Zp_ptr, pos_ptr, a_ptr, Y_ptr,
    T, H, tk_pad, K: tl.constexpr,
    BLOCK_K: tl.constexpr,          # next_pow2(K)
    BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """提前将所有列的pos/a读进寄存器，消除串行依赖，循环里面只留取寄存器地址"""
    '''[prefill] T=8192 K=8 H=2048 bf16
    bt=16 bh=256 w=8  1178.7us  IQR  3.9   256.2 GB/s
    bt=16 bh=128 w=4  1189.0us  IQR 20.7   254.0 GB/s
    bt=16 bh=128 w=8  1192.3us  IQR  7.0   253.3 GB/s
    bt= 8 bh=128 w=8  1226.2us  IQR  4.0   246.3 GB/s
    
    '''
    b_t = tl.program_id(0)
    b_h = tl.program_id(1)
    off_t = tl.arange(0, BLOCK_T)
    off_h = tl.arange(0, BLOCK_H)
    off_k = tl.arange(0, BLOCK_K)

    t_idx = b_t * BLOCK_T + off_t
    h_idx = b_h * BLOCK_H + off_h

    mask_t = t_idx < T
    mask_h = h_idx < H
    mask_k = off_k < K

    m2 = mask_t[:, None] & mask_k[None, :]
    p_t = tl.load(pos_ptr + t_idx[:, None] * K + off_k[None, :], mask=m2, other=0)
    w_t = tl.load(a_ptr + t_idx[:, None] * K + off_k[None, :], mask=m2, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(K):
        # 用 tl.gather 取第 k 列, 而不是 (off_k == k) 乘加:
        # 后者是对 K 轴的求和, 虽然只加一个非零项是精确的, 但会让
        # "kernel 里不得出现对 K 维的求和" 这条静态检查失效.
        idx = tl.full((BLOCK_T, 1), k, tl.int32)
        pos_k = tl.gather(p_t, idx, axis=1)      # [BLOCK_T, 1]
        a_k = tl.gather(w_t, idx, axis=1)        # [BLOCK_T, 1]

        mask_tk = mask_t[:, None] & mask_h[None, :] & (pos_k < tk_pad)
        z_k = tl.load(Zp_ptr + pos_k * H + h_idx[None, :],
                      mask=mask_tk, other=0.0).to(tl.float32)
        acc += z_k * a_k

    acc = acc.to(Y_ptr.dtype.element_ty)
    tl.store(Y_ptr + t_idx[:, None] * H + h_idx[None, :], acc,
             mask=mask_t[:, None] & mask_h[None, :])

@triton.jit
def kernel_combine_tokens(
    Zp_ptr, pos_ptr, a_ptr, Y_ptr,
    T, H, tk_pad, K: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr
):
    b_t = tl.program_id(0)
    b_h = tl.program_id(1)
    off_t = tl.arange(0, BLOCK_T)
    off_h = tl.arange(0, BLOCK_H)

    t_idx = (b_t * BLOCK_T + off_t)
    h_idx = b_h * BLOCK_H + off_h

    mask_t = t_idx < T
    mask_h = h_idx < H

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(K):    # static range是编译期常量要求输入的时候K也是constexpr
        # 指针不能和整数比较, 先load出pos再判断; 名字也改成addr避免误读成索引
        pos_addr = pos_ptr + t_idx[:, None] * K + k
        pos_k = tl.load(pos_addr, mask=mask_t[:, None], other=0)
        mask_tk = mask_t[:, None] & mask_h[None, :] & (pos_k < tk_pad) # 越界保护盯的是pos_k, 不是slot
        z_k = tl.load(Zp_ptr + pos_k * H + h_idx, 
                    mask=mask_tk, other=0.0).to(tl.float32) 
        a_k = tl.load(a_ptr + t_idx[:, None] * K + k, 
                    mask=mask_t[:, None], other=0.0).to(tl.float32)
        acc += z_k * a_k # 一次舍入怎么办
    acc = acc.to(Y_ptr.dtype.element_ty)
    # 两个一维张量长度不同不能广播, 必须显式加轴成 [BLOCK_T, 1] 与 [1, BLOCK_H]
    tl.store(Y_ptr + t_idx[:, None] * H + h_idx[None, :], acc, 
             mask=mask_t[:, None] & mask_h[None, :])

def combine_tokens_v2(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor, Y: torch.Tensor | None = None,
                   block_t: int | None = None, block_h: int | None = None,
                   num_warps: int | None = None,
                   check_pos: bool = True) -> torch.Tensor:
    if not isinstance(pos, torch.Tensor):
        pos = torch.as_tensor(pos, dtype=torch.int32, device=Zp.device)
    if not isinstance(a, torch.Tensor):
        a = torch.as_tensor(a, dtype=torch.float32, device=Zp.device)

    assert pos.dim() == 2 and a.dim() == 2
    assert pos.shape == a.shape
    assert pos.device.type == a.device.type == Zp.device.type == "cuda"
    assert pos.device == a.device == Zp.device

    n_rows, H = Zp.shape
    T, K = pos.shape
    assert K >= 1, f"K must be >= 1, got {K}"

    if check_pos and T > 0:
        assert bool(((pos >= 0) & (pos < n_rows)).all()), "pos值域错误"

    if not Zp.is_contiguous():
        Zp = Zp.contiguous()
    if not pos.is_contiguous():
        pos = pos.contiguous()
    if not a.is_contiguous():
        a = a.contiguous()

    if Y is None:
        Y = torch.empty((T, H), dtype=Zp.dtype, device=Zp.device)
    else: 
        assert Y.shape == (T, H)
        assert Y.dtype == Zp.dtype
        assert Y.device == Zp.device

    if T == 0 or H == 0:
        return Y

    if block_h is None:
        block_h = min(256, triton.next_power_of_2(H))
    if block_t is None:
        block_t = 16
    if num_warps is None:
        num_warps = 4
    block_k = triton.next_power_of_2(K)
    assert num_warps in (1, 2, 4, 8, 16, 32), f"num_warps={num_warps} 必须是2的幂且<=32"

    grid = (triton.cdiv(T, block_t), triton.cdiv(H, block_h))
    kernel_combine_tokens_v2[grid](
        Zp, pos, a, Y, T, H, n_rows, 
        K=K, BLOCK_K=block_k, BLOCK_H=block_h, 
        BLOCK_T=block_t, num_warps=num_warps,
    )
    return Y

def combine_tokens(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor, Y: torch.Tensor | None = None,
                   block_t: int | None = None, block_h: int | None = None,
                   num_warps: int | None = None,
                   check_pos: bool = True) -> torch.Tensor:
    """Zp[tk_pad,H] + pos[T,K] + a[T,K] -> Y[T,H]

    K 是编译期维度, 换 K 会重新编译;
    Y 复用时形状/dtype/device 必须与 (T,H)/Zp.dtype/Zp.device 一致;
    check_pos=False 会跳过 pos 值域检查, 省掉一次 device 归约与同步;
    num_warps 只影响线程划分, 不改变归约顺序, 因此不应改变位模式.
    """
    if not isinstance(pos, torch.Tensor):
        pos = torch.as_tensor(pos, dtype=torch.int32, device=Zp.device)
    if not isinstance(a, torch.Tensor):
        a = torch.as_tensor(a, dtype=torch.float32, device=Zp.device)

    assert pos.dim() == 2 and a.dim() == 2
    assert pos.shape == a.shape
    assert pos.device.type == a.device.type == Zp.device.type == "cuda"
    assert pos.device == a.device == Zp.device

    n_rows, H = Zp.shape
    T, K = pos.shape
    assert K >= 1, f"K must be >= 1, got {K}"

    # pos 来自 build_perm, 值域上游已保证; 这里只在需要时检查一次归约
    if check_pos and T > 0:
        assert bool(((pos >= 0) & (pos < n_rows)).all()), "pos值域错误"

    if not Zp.is_contiguous():
        Zp = Zp.contiguous()
    if not pos.is_contiguous():
        pos = pos.contiguous()
    if not a.is_contiguous():
        a = a.contiguous()

    if Y is None:
        Y = torch.empty((T, H), dtype=Zp.dtype, device=Zp.device)
    else: 
        assert Y.shape == (T, H)
        assert Y.dtype == Zp.dtype
        assert Y.device == Zp.device

    if T == 0 or H == 0:
        return Y

    if block_h is None:
        block_h = min(256, triton.next_power_of_2(H))
    if block_t is None:
        block_t = 16
    if num_warps is None:
        num_warps = 4
    assert num_warps in (1, 2, 4, 8, 16, 32), f"num_warps={num_warps} 必须是2的幂且<=32"

    # tk_pad 来自 Zp.shape[0], host 已知, 直接当运行期标量传, 不再分配张量
    grid = (triton.cdiv(T, block_t), triton.cdiv(H, block_h))
    kernel_combine_tokens[grid](
        Zp, pos, a, Y, T, H, n_rows, 
        K=K, BLOCK_H=block_h, BLOCK_T=block_t,
        num_warps=num_warps,
    )
    return Y
