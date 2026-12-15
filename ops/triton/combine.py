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

        mask_tk = mask_t[:, None] & mask_h[None, :] & (pos_k < tk_pad) & (pos_k >= 0) 
        # pos可能是负数表示无效
        pos_safe = tl.maximum(0, pos_k)
        z_k = tl.load(Zp_ptr + pos_safe * H + h_idx[None, :],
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
                   check_pos: bool = False) -> torch.Tensor:
    """check_pos应该作为单测开关 检查pos时会引入d2h同步 只有在测试时候才传入True"""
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

    # check_pos应该作为单测开关 检查pos时会引入d2h同步 只有在测试时候才传入True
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


# ---------------直接读[T, K, H]进行K维度归约 适配vllm的workspace 少一次pos的HBM读取------------
@triton.jit
def kernel_combine_contiguous(Z_ptr, a_ptr, Y_ptr,
                              H, T,
                              stride_zt, stride_zk, stride_zh,
                              stride_at, stride_ak,
                              stride_yt, stride_yh, 
                              K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
                              HAS_WEIGHT: tl.constexpr):
    """
    input: Z[T, K, H] a[T, K]权重 
    output: Y[T, H]
    """
    b_t = tl.program_id(0)
    b_h = tl.program_id(1)

    t_idx = (b_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    h_idx = b_h * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_t = t_idx < T
    mask_h = h_idx < H

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k0 in tl.static_range(0, K): # K较小时用static不会对寄存器造成过大压力同时能减少循环指令开销
        # 重复地址计算优化
        Z_k = tl.load(Z_ptr + t_idx[:, None] * stride_zt + k0 * stride_zk + h_idx[None, :] * stride_zh,
                      mask=mask_t[:, None] & mask_h[None, :], other=0.0)
        if HAS_WEIGHT:
            a_k = tl.load(a_ptr + t_idx[:, None] * stride_at + k0 * stride_ak,
                        mask=mask_t[:, None], other=0.0)
            acc += Z_k.to(tl.float32) * a_k.to(tl.float32) # 防止在低精度下完成乘法
        else:
            acc += Z_k.to(tl.float32)
    tl.store(Y_ptr + t_idx[:, None] * stride_yt + h_idx[None, :] * stride_yh,
             acc.to(Y_ptr.dtype.element_ty), mask=mask_t[:, None] & mask_h[None, :])

def combine_contiguous(Z: torch.Tensor, a: torch.Tensor | None = None, 
                       Y: torch.Tensor | None = None):
    """
    input: Z[T, K, H] a[T, K]权重 
    output: Y[T, H]
    减少pos中间量HBM 更适配vllm
    """
    assert isinstance(Z, torch.Tensor)
    assert Z.dim() == 3
    assert Z.device.type == "cuda"
    assert Z.is_contiguous()
    
    T, K, H = Z.shape
    if T == 0 or H == 0:
        return Y
    
    if Y is None:
        Y = torch.empty((T, H), dtype=Z.dtype, device=Z.device)
    else:
        assert isinstance(Y, torch.Tensor)
        assert Y.device == Z.device
        assert Y.dtype == Z.dtype
        assert Y.shape == (T, H)

    HAS_WEIGHT = True
    if a is None:
        # a = torch.ones((T, K), dtype=Z.dtype, device=Z.device) # 权重额外占内存，用判断在算子内判断
        HAS_WEIGHT = False
        stride_at, stride_ak = 0, 0
    else:
        assert isinstance(a, torch.Tensor)
        assert a.shape == (T, K)
        assert a.device == Z.device
        assert a.dtype in (torch.float32, torch.bfloat16, torch.float16)
        stride_at, stride_ak = a.stride(0), a.stride(1)

    # H较大时优先拉BLOCK_H、压小BLOCK_T 兼顾Decode与Prefill
    BLOCK_T = (1 if H >= 256 else min(16, triton.next_power_of_2(T))) if T <= 16 else 8 # prefill大T场景应该增加T的并发
    BLOCK_H = min(256, max(32, triton.next_power_of_2(H)))

    with torch.cuda.device(Z.device):
        kernel_combine_contiguous[(triton.cdiv(T, BLOCK_T), triton.cdiv(H, BLOCK_H))](
            Z, a, Y, H, T, Z.stride(0), Z.stride(1), Z.stride(2),
            stride_at, stride_ak, Y.stride(0), Y.stride(1), 
            K=K, BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, HAS_WEIGHT=HAS_WEIGHT,
        )
    return Y