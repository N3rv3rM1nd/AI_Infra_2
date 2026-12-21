import torch
import triton
import triton.language as tl

# 对stride注释int类型会导致triton编译对标量参数的特化分析静默退化
# 多级流水线退化成单一流水线 逐元素地址计算将单线程寄存器撑爆上限导致HBM局部内存寄存器溢出
@triton.jit
def kernel_grouped_gemm_fwd(A_ptr, B_ptr, block_to_expert_ptr, tk_pad_ptr, C_ptr, perm_ptr,
                            N, K, M_cap, total_slots, stride_am, stride_ak, 
                            stride_be, stride_bk, stride_bn,
                            stride_cm, stride_cn, 
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                            INPUT_PRECISION: tl.constexpr,
                            GROUP_SIZE_M: tl.constexpr, EVEN_K: tl.constexpr,
                            PERM_GATHER: tl.constexpr, TOP_K: tl.constexpr):
    """
    input: A[M_cap, K] B[E, K, N] block_to_expert[n_blocks_max] tk_pad
    output: C[M_cap, N]
    
    1220优化: 将2维朴素网格分配用2D swizzling优化
    1221优化: 加入PERM_GATHER参数直接根据perm查表省去permute_rows算子
    input: A[T, K] perm[M_cap]([-1, T * TOP_K]) 其余一致
    """
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if GROUP_SIZE_M == 1:    
        b_m = pid // num_pid_n
        b_n = pid % num_pid_n
    else:
        num_pid_m = tl.cdiv(M_cap, BLOCK_M)
        num_pid_in_group = num_pid_n * GROUP_SIZE_M 
        # 只用按M切分 N维度交给硬件侧并发CTA上限 并发滑动窗口
        group_id = pid // num_pid_in_group 
        first_pid_m = group_id * GROUP_SIZE_M
        group_size = min(num_pid_m - first_pid_m, GROUP_SIZE_M) 
        # 最后一块不足GROUP_SIZE保护
        b_m = first_pid_m + ((pid % num_pid_in_group) % group_size)
        b_n = (pid % num_pid_in_group) // group_size

    tk_pad = tl.load(tk_pad_ptr)
    if b_m * BLOCK_M >= tk_pad: # 尽可能早的判断
        return

    m_idx = b_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_idx = m_idx.to(tl.int64) # 随着batch线性增大
    n_idx = b_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_idx = tl.arange(0, BLOCK_K)
    expert_id = tl.load(block_to_expert_ptr + b_m).to(tl.int64) # 同一M维度都是一个专家
    
    mask_m = m_idx < tk_pad
    mask_n = n_idx < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # 指针初始化留在循环外 方便cp.async流水线建立和debug
    n_idx_safe = n_idx % N # 防止右边界溢出 省一个mask
    n_idx_safe = n_idx_safe.to(tl.int64)

    if PERM_GATHER:
        slot = tl.load(perm_ptr + m_idx, mask=mask_m, other=-1)
        valid_a = mask_m & (slot > -1) & (slot < total_slots) # 保留原mask_m给最终store写0, 单独用valid_a保护A加载
        src_row = (tl.maximum(0, slot) // TOP_K).to(tl.int64)
        a_ptrs = A_ptr + src_row[:, None] * stride_am + k_idx[None, :] * stride_ak
    else:
        valid_a = mask_m
        a_ptrs = A_ptr + m_idx[:, None] * stride_am + k_idx[None, :] * stride_ak
    b_ptrs = B_ptr + expert_id * stride_be + k_idx[:, None] * stride_bk + n_idx_safe[None, :] * stride_bn

    for k0 in tl.range(0, K, BLOCK_K):
        if EVEN_K:
            A_m = tl.load(a_ptrs, mask=valid_a[:, None], other=0.0)
            B_m = tl.load(b_ptrs)
        else:
            mask_k = k_idx + k0 < K
            A_m = tl.load(a_ptrs, mask=mask_k[None, :] & valid_a[:, None], other=0.0)
            B_m = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
        a_ptrs += stride_ak * BLOCK_K
        b_ptrs += stride_bk * BLOCK_K
        # 矩阵乘累加
        acc = tl.dot(A_m, B_m, acc, input_precision=INPUT_PRECISION) # 默认tf32
    tl.store(C_ptr + m_idx[:, None] * stride_cm + n_idx[None, :] * stride_cn, 
             acc.to(C_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])

@triton.jit
def kernel_grouped_gemm_dw(X_ptr, dY_ptr, offs_ptr, dW_ptr,
                           K, N,  
                           stride_xm, stride_xk, stride_dym,
                           stride_dyn, stride_dwe, stride_dwk, stride_dwn, 
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                           INPUT_PRECISION: tl.constexpr):
    """
    input: X[M_cap, K] dY[M_cap, N] offsets[E + 1]
    output: dW[E, K, N]
    在kernel内按照转置的顺序读取
    """
    expert_id = tl.program_id(2) # e作为第一维度，分配变成不同专家相邻block X_e和dY_e无法得到很好的复用
    expert_id = expert_id.to(tl.int64) # E * K * N 溢出
    b_k = tl.program_id(1) # K和N的顺序可以拍成1D+swizzling优化
    b_n = tl.program_id(0)
    m_start = tl.load(offs_ptr + expert_id)
    m_end = tl.load(offs_ptr + expert_id + 1)

    k_idx = b_k * BLOCK_K + tl.arange(0, BLOCK_K)
    n_idx = b_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_k = k_idx < K
    mask_n = n_idx < N

    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m0 in tl.range(m_start, m_end, BLOCK_M):
        m_idx = m0 + tl.arange(0, BLOCK_M)
        m_idx = m_idx.to(tl.int64)
        mask_m = m_idx < m_end # 可能m_end不一定被BLOCK_M整除
        X_m = tl.load(X_ptr + m_idx[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                            mask_m[:, None] & mask_k[None, :], other=0.0) 
        X_m_trans = tl.trans(X_m)
        # 或者行主序读 tl.trans() 必须行主序读 再加tl.trans 后者trans几乎没有时间开销 前者跨L2cache读延迟增加
        dY_m = tl.load(dY_ptr + m_idx[:, None] * stride_dym + n_idx[None, :] * stride_dyn,
                       mask=mask_n[None, :] & mask_m[:, None], other=0.0)
        acc = tl.dot(X_m_trans, dY_m, acc, input_precision=INPUT_PRECISION) # 默认在TF32上运算
    tl.store(dW_ptr + expert_id * stride_dwe + k_idx[:, None] * stride_dwk + n_idx[None, :] * stride_dwn,
             acc.to(dW_ptr.dtype.element_ty),
             mask=mask_k[:, None] & mask_n[None, :])

def grouped_gemm_fwd(a: torch.Tensor, b: torch.Tensor, block_to_expert: torch.Tensor,
                     tk_pad: torch.Tensor, block_size: int, c: torch.Tensor | None = None,
                     perm: torch.Tensor | None = None, top_k: int = 1):
    """Wrapper: 
    input: A[M_cap, K] B[E, K, N] block_to_expert[n_blocks_max] tk_pad block_size
    output: C[M_cap, N]
    block_size: 上游permute对专家补齐的粒度 BLOCK_M直接用这个值最好
    
    1221优化 融合permute GEMM1 Activation三个算子 给GEMM1加入PERM_GATHER参数
            a[T, K] 改变上游传入维度 这里应该根据PERM_GATHER判断
    """
    assert (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and 
            isinstance(block_to_expert, torch.Tensor) and isinstance(tk_pad, torch.Tensor))
    assert a.dim() == 2 and b.dim() == 3
    assert a.is_cuda and a.device == b.device
    assert a.shape[1] == b.shape[1]
    assert a.dtype == b.dtype # tl.dot左右操作数dtype不一致会编译报错
    assert tk_pad.device == a.device and a.device == block_to_expert.device
    assert block_to_expert.dim() == 1 and block_to_expert.is_contiguous()
    
    # 单一真相源: 由perm是否传入自动决定PERM_GATHER, 避免PERM_GATHER=True但perm=None的非法组合且兼容旧调用方
    PERM_GATHER = perm is not None
    if PERM_GATHER:
        M_cap = perm.shape[0]
        total_slots = a.shape[0] * top_k
        K = a.shape[1]
        # 如果这里传入perm是None应该报错还是退化成PERM_GATHER = False? 可是上游a传入已经不是原维度
    else:
        M_cap, K = a.shape
        total_slots = M_cap
    
    E, _, N = b.shape
    assert block_to_expert.shape[0] >= M_cap // block_size

    if not a.is_contiguous(): # b不用多余保证连续 反向会多一次拷贝 
    # a在反向传进来的dY可能是非连续视图 应该直接contiguous增加训练容错
        a = a.contiguous()

    prec = "ieee" if a.dtype == torch.float32 else "tf32" # bf16时用tf32计算不会有影响

    if c is None:
        c = torch.empty(M_cap, N, dtype=a.dtype, device=a.device)
    else:
        assert c.shape == (M_cap, N)
        assert c.dtype == a.dtype 
        assert c.device == a.device

    assert tk_pad.numel() == 1
    assert M_cap % block_size == 0, f"M_cap不能被block_size整除"
    assert block_size >= 16 and (block_size & (block_size - 1)) == 0 # 检验是否2的n次方

    n_max_blocks = M_cap // block_size

    # 动态分档配置
    BLOCK_M = block_size
    if a.dtype == torch.float32:
        BLOCK_N = max(16, min(64, triton.next_power_of_2(N)))
        BLOCK_K = max(16, min(32, triton.next_power_of_2(K)))
        GROUP_SIZE_M = 8 if n_max_blocks >= 32 else 1
        num_warps = 4
        num_stages = 3
    else:
        BLOCK_K = 64
        if BLOCK_M <= 16:
            BLOCK_N = max(16, min(64, triton.next_power_of_2(N)))
            GROUP_SIZE_M = 1
            num_warps = 4
            num_stages = 4
        elif BLOCK_M <= 32:
            BLOCK_N = 128 if N >= 128 else max(16, min(64, triton.next_power_of_2(N)))
            GROUP_SIZE_M = 4 if n_max_blocks >= 16 else 1
            num_warps = 4 if BLOCK_N <= 64 else 8
            num_stages = 3
        else:
            BLOCK_N = 128 if N >= 128 else max(16, min(64, triton.next_power_of_2(N)))
            GROUP_SIZE_M = 8 if n_max_blocks >= 16 else 1
            num_warps = 8 if BLOCK_N >= 128 else 4
            num_stages = 3

    n_m_blocks = M_cap // BLOCK_M
    grid = (n_m_blocks * triton.cdiv(N, BLOCK_N),)
    with torch.cuda.device(a.device):
        kernel_grouped_gemm_fwd[grid](
            a, b, block_to_expert, tk_pad, c, perm if PERM_GATHER else block_to_expert,
            N, K, M_cap, total_slots, a.stride(0), a.stride(1), 
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            INPUT_PRECISION=prec, GROUP_SIZE_M=GROUP_SIZE_M,
            EVEN_K=(K % BLOCK_K) == 0, PERM_GATHER=PERM_GATHER, TOP_K=top_k, 
            num_warps=num_warps, num_stages=num_stages
        )
    return c

def grouped_gemm_dw(x: torch.Tensor, dY: torch.Tensor, offsets: torch.Tensor,
                    dw: torch.Tensor | None = None):
    """wrapper: Grouped_mm反向传播 
    input: X[M_cap, K] dY[M_cap, N] offsets[E + 1]
    output: dW[E, K, N]"""
    assert (isinstance(x, torch.Tensor) and isinstance(dY, torch.Tensor) 
            and isinstance(offsets, torch.Tensor))
    assert x.is_cuda and x.device == dY.device == offsets.device
    assert x.dim() == dY.dim() == 2 and offsets.dim() == 1
    assert x.shape[0] == dY.shape[0]
    assert x.dtype == dY.dtype # tl.dot协议

    if not offsets.is_contiguous():
        offsets = offsets.contiguous()

    M_cap, K = x.shape
    N, E = dY.shape[1], offsets.shape[0] - 1

    if dw is None:
        # kernel侧对空专家进行了写0 empty初始化不会出现污染
        dw = torch.empty(E, K, N, dtype=x.dtype, device=x.device)
    else:
        assert dw.device == x.device
        assert dw.dtype == x.dtype
        assert dw.shape == (E, K, N)

    prec = "ieee" if x.dtype == torch.float32 else "tf32"

    BLOCK_M = 32 # 无需对齐block_size
    BLOCK_K = max(16, min(64, triton.next_power_of_2(K)))
    BLOCK_N = max(16, min(64, triton.next_power_of_2(N)))

    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K), E)
    with torch.cuda.device(x.device):
        kernel_grouped_gemm_dw[grid](
            x, dY, offsets, dw, 
            K, N, x.stride(0), x.stride(1),
            dY.stride(0), dY.stride(1), dw.stride(0),
            dw.stride(1), dw.stride(2), BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, INPUT_PRECISION=prec
        )
    return dw 

class GroupedMMFunction(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, w: torch.Tensor, block_to_expert: torch.Tensor, 
                offsets: torch.Tensor, tk_pad: torch.Tensor, block_size: int):
        """
        _Grouped_mm前向
        """
        y = grouped_gemm_fwd(x, w, block_to_expert, tk_pad, block_size)
        return y

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, w, block_to_expert, offsets, tk_pad, block_size = inputs
        ctx.save_for_backward(x, w, block_to_expert, offsets, tk_pad)
        ctx.block_size = block_size

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dY):
        x, w, block_to_expert, offsets, tk_pad = ctx.saved_tensors
        dY = dY.to(x.dtype).contiguous() # 上游回来精度需要同步 tl.dot协议
        if ctx.needs_input_grad[1]:
            dw = grouped_gemm_dw(x, dY, offsets)
        else: 
            dw = None
        if ctx.needs_input_grad[0]:
            dx = grouped_gemm_fwd(dY, w.transpose(1, 2), block_to_expert, 
                                tk_pad, ctx.block_size) # 一个算子复用
        else:
            dx = None
        return (dx, dw, None, None, None, None)

def triton_grouped_mm(x: torch.Tensor, w: torch.Tensor, block_to_expert: torch.Tensor,
                      offsets: torch.Tensor, tk_pad: torch.Tensor, block_size: int):
    """GroupedMMFunction 入口"""
    return GroupedMMFunction.apply(x, w, block_to_expert, offsets, tk_pad, block_size)

# -------------GEMM1和activation融合----------
@triton.jit
def kernel_grouped_gemm_swiglu(A_ptr, B_ptr, block_to_expert_ptr, tk_pad_ptr, C_ptr, perm_ptr,
                               N, K, M_cap, total_slots, stride_am, stride_ak, 
                               stride_be, stride_bk, stride_bn,
                               stride_cm, stride_cn, 
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                               INPUT_PRECISION: tl.constexpr,
                               GROUP_SIZE_M: tl.constexpr, EVEN_K: tl.constexpr,
                               PERM_GATHER: tl.constexpr, TOP_K: tl.constexpr):
    """融合原kernel_grouped_gemm_fwd和self.activation算子
    input: a[T, K] b[E, K, 2 * N] perm[M_cap] block_to_expert[n_blocks_max]
    output: C[M_cap, N]
    ！！！在该算子中N含义为I维度！！！ 上游传入N数值应该为I
    """
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if GROUP_SIZE_M == 1:    
        b_m = pid // num_pid_n
        b_n = pid % num_pid_n
    else:
        num_pid_m = tl.cdiv(M_cap, BLOCK_M)
        num_pid_in_group = num_pid_n * GROUP_SIZE_M 
        # 只用按M切分 N维度交给硬件侧并发CTA上限 并发滑动窗口
        group_id = pid // num_pid_in_group 
        first_pid_m = group_id * GROUP_SIZE_M
        group_size = min(num_pid_m - first_pid_m, GROUP_SIZE_M) 
        # 最后一块不足GROUP_SIZE保护
        b_m = first_pid_m + ((pid % num_pid_in_group) % group_size)
        b_n = (pid % num_pid_in_group) // group_size

    tk_pad = tl.load(tk_pad_ptr)
    if b_m * BLOCK_M >= tk_pad: # 尽可能早的判断
        return

    m_idx = b_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_idx = m_idx.to(tl.int64) # 随着batch线性增大
    n_idx = b_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_idx = n_idx.to(tl.int64)
    k_idx = tl.arange(0, BLOCK_K)
    expert_id = tl.load(block_to_expert_ptr + b_m).to(tl.int64) # 同一M维度都是一个专家
    
    mask_m = m_idx < tk_pad
    mask_n = n_idx < N

    # 指针初始化留在循环外 方便cp.async流水线建立和debug
    n_idx_safe = n_idx % N # 防止右边界溢出 省一个mask
    n_idx_safe = n_idx_safe.to(tl.int64)

    if PERM_GATHER:
        slot = tl.load(perm_ptr + m_idx, mask=mask_m, other=-1)
        valid_a = mask_m & (slot > -1) & (slot < total_slots)
        src_row = (tl.maximum(0, slot) // TOP_K).to(tl.int64)
        a_ptrs = A_ptr + src_row[:, None] * stride_am + k_idx[None, :] * stride_ak
    else:
        a_ptrs = A_ptr + m_idx[:, None] * stride_am + k_idx[None, :] * stride_ak
        valid_a = mask_m
    b_ptrs_base = B_ptr + expert_id * stride_be + k_idx[:, None] * stride_bk
    b_gate_ptrs = b_ptrs_base + n_idx_safe[None, :] * stride_bn # vllm中gate权重在前
    b_up_ptrs = b_ptrs_base + (n_idx_safe + N)[None, :] * stride_bn

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        if EVEN_K:
            A_m = tl.load(a_ptrs, mask=valid_a[:, None], other=0.0)
            B_m_gate = tl.load(b_gate_ptrs)
            B_m_up = tl.load(b_up_ptrs)
        else:
            mask_k = k_idx + k0 < K
            A_m = tl.load(a_ptrs, mask=mask_k[None, :] & valid_a[:, None], other=0.0)
            B_m_gate = tl.load(b_gate_ptrs, mask=mask_k[:, None], other=0.0)
            B_m_up = tl.load(b_up_ptrs, mask=mask_k[:, None], other=0.0)            
        a_ptrs += stride_ak * BLOCK_K
        b_gate_ptrs += stride_bk * BLOCK_K
        b_up_ptrs += stride_bk * BLOCK_K
        # 矩阵乘累加
        acc_u = tl.dot(A_m, B_m_up, acc_u, input_precision=INPUT_PRECISION)
        acc_g = tl.dot(A_m, B_m_gate, acc_g, input_precision=INPUT_PRECISION)
    acc = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(
        C_ptr + m_idx[:, None] * stride_cm + n_idx[None, :] * stride_cn,
        acc.to(C_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :]
    )

def grouped_gemm_swiglu_fwd(a: torch.Tensor, b: torch.Tensor, block_to_expert: torch.Tensor,
                            tk_pad: torch.Tensor, block_size: int, c: torch.Tensor | None = None,
                            perm: torch.Tensor | None = None, top_k: int = 1):
    """Wrapper: 
    input: A[M_cap, K] / A[T, K] B[E, K, N] block_to_expert[n_blocks_max] tk_pad block_size
    output: C[M_cap, N]
    block_size: 上游permute对专家补齐的粒度 BLOCK_M直接用这个值最好
    
    1221优化 融合permute GEMM1 Activation三个算子 给GEMM1加入PERM_GATHER参数
            a[T, K] 改变上游传入维度 这里应该根据PERM_GATHER判断
            下游kernel传入N含义变为I维度 原2 * I维度
    """
    assert (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and 
            isinstance(block_to_expert, torch.Tensor) and isinstance(tk_pad, torch.Tensor))
    assert a.dim() == 2 and b.dim() == 3
    assert a.is_cuda and a.device == b.device
    assert a.shape[1] == b.shape[1]
    assert a.dtype == b.dtype # tl.dot左右操作数dtype不一致会编译报错
    assert tk_pad.device == a.device and a.device == block_to_expert.device
    assert block_to_expert.dim() == 1 and block_to_expert.is_contiguous()
    
    # 单一真相源: 由perm是否传入自动决定PERM_GATHER, 避免PERM_GATHER=True但perm=None的非法组合且兼容直读路径
    PERM_GATHER = perm is not None
    if PERM_GATHER:
        M_cap = perm.shape[0]
        total_slots = a.shape[0] * top_k
        K = a.shape[1]
        # 如果这里传入perm是None应该报错还是退化成PERM_GATHER = False? 可是上游a传入已经不是原维度
    else:
        M_cap, K = a.shape
        total_slots = M_cap
    
    E, _, N = b.shape
    N = N // 2 # N含义变为中间隐藏层维度I而非原本2 * I维度
    assert block_to_expert.shape[0] >= M_cap // block_size

    if not a.is_contiguous(): # b不用多余保证连续 反向会多一次拷贝 
    # a在反向传进来的dY可能是非连续视图 应该直接contiguous增加训练容错
        a = a.contiguous()

    prec = "ieee" if a.dtype == torch.float32 else "tf32" # bf16时用tf32计算不会有影响

    if c is None:
        c = torch.empty(M_cap, N, dtype=a.dtype, device=a.device)
    else:
        assert c.shape == (M_cap, N)
        assert c.dtype == a.dtype 
        assert c.device == a.device

    assert tk_pad.numel() == 1
    assert M_cap % block_size == 0, f"M_cap不能被block_size整除"
    assert block_size >= 16 and (block_size & (block_size - 1)) == 0 # 检验是否2的n次方

    n_max_blocks = M_cap // block_size

    # 动态分档配置
    BLOCK_M = block_size
    if a.dtype == torch.float32:
        BLOCK_N = 32
        BLOCK_K = 32
        GROUP_SIZE_M = 4
        num_warps = 4
        num_stages = 2
    else:
        BLOCK_K = 64 # 保证batch-invariance
        if BLOCK_M <= 16:
            BLOCK_N = 32 if N >= 32 else 16
            GROUP_SIZE_M = 1
            num_warps = 4
            num_stages = 3
        elif BLOCK_M <= 32:
            BLOCK_N = 64 if N >= 64 else 32            
            GROUP_SIZE_M = 4 if n_max_blocks >= 16 else 1
            num_warps = 8
            num_stages = 3
        else:
            BLOCK_N = 64 if N >= 64 else 32
            GROUP_SIZE_M = 8 if n_max_blocks >= 16 else 1
            num_warps = 8
            num_stages = 3

    n_m_blocks = M_cap // BLOCK_M
    grid = (n_m_blocks * triton.cdiv(N, BLOCK_N),)
    with torch.cuda.device(a.device):
        kernel_grouped_gemm_swiglu[grid](
            a, b, block_to_expert, tk_pad, c, perm if PERM_GATHER else block_to_expert,
            N, K, M_cap, total_slots, a.stride(0), a.stride(1), 
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            INPUT_PRECISION=prec, GROUP_SIZE_M=GROUP_SIZE_M,
            EVEN_K=(K % BLOCK_K) == 0, PERM_GATHER=PERM_GATHER, TOP_K=top_k, 
            num_warps=num_warps, num_stages=num_stages
        )
    return c