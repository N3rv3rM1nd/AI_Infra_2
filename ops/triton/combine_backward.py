import torch
import triton
import triton.language as tl

@triton.jit
def kernel_combine_backward(Zp_ptr, pos_ptr, a_ptr, dY_ptr, tk_pad,
                            dZp_ptr, da_ptr, K, H, 
                            NEED_DZP: tl.constexpr, NEED_DA: tl.constexpr,
                            BLOCK_K: tl.constexpr, BLOCK_H: tl.constexpr):
    """
    input: Zp[tk_pad, H] pos[T, K] a[T, K] dY[T, H] dZp[tk_pad, H] da[T, K]
    output: dZp da
    """
    t = tl.program_id(0) # 一个token一个program
    k_off = tl.arange(0, BLOCK_K)
    h_off = tl.arange(0, BLOCK_H)
    mask_k = k_off < K

    pos_k = tl.load(pos_ptr + t * K + k_off, mask=mask_k, other=0)
    a_k = tl.load(a_ptr + t * K + k_off, mask=mask_k, other=0.0).to(tl.float32) 
    # 内部统一fp32计算 不能依赖外部变量精度

    mask_pos = mask_k & (pos_k >= 0) & (pos_k < tk_pad)
    acc = tl.zeros((BLOCK_K, ), dtype=tl.float32)

    for h in tl.range(0, H, BLOCK_H): # staitc_range的取舍
        h_idx = h + h_off
        mask_h = h_idx < H
        dY_h = tl.load(dY_ptr + t * H + h_idx, mask=mask_h, other=0.0).to(tl.float32)

        if NEED_DZP:
            ptrs = dZp_ptr + pos_k[:, None] * H + h_idx[None, :]
            val = a_k[:, None] * dY_h[None, :]
            tl.store(ptrs, val.to(dZp_ptr.dtype.element_ty),
                    mask=mask_pos[:, None] & mask_h[None, :])

        if NEED_DA:
            z = tl.load(Zp_ptr + pos_k[:, None] * H + h_idx[None, :],
                          mask=mask_h[None, :] & mask_pos[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(dY_h[None, :] * z, axis=1) # 整个H维度在一个program中归约
    if NEED_DA:
        tl.store(da_ptr + t * K + k_off, acc.to(da_ptr.dtype.element_ty), mask=mask_k)

def combine_backward(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor, dY: torch.Tensor, 
                     tk_pad: int | None = None, full_cover: bool = False, # 调用方根据dZp覆盖情况选择empty或者zeros创建dZp
                     need_da: bool = True, need_dzp: bool = True, block_k: int | None = None,
                     block_h: int | None = None, num_warps: int | None = None):
    """
    combine_backward(Zp[tk_pad,H], pos[T,K], a[T,K], dY[T,H]) -> (dZp, da)
    dZp: [tk_pad, H], dtype 同 Zp; 只有被 pos 引用的行有值, 其余保持传入值(默认 0)
    da : [T, K], dtype 同 a; need_da=False 时返回 None
    """
    if need_dzp is False and need_da is False:
        raise ValueError("no grad")

    T, K = pos.shape
    H = dY.shape[-1]
    assert dY.shape == (T, H)
    if need_da:
        assert Zp.dim() == 2 # Zp在不进行梯度求导时候应该是传入0
        assert Zp.is_contiguous()
        assert Zp.is_floating_point()
        assert Zp.shape[1] == H
        assert Zp.shape[-1] * Zp.shape[0] < 2 ** 31
        if tk_pad is None:
            tk_pad = Zp.shape[0]
        else:
            assert 0 <= tk_pad <= Zp.shape[0]
    else:
        if tk_pad is None:
            # 没显式传 tk_pad 时，只允许从真实 2D Zp 推导，拒绝 empty(0) 占位张量
            if Zp is None or Zp.dim() != 2:
                raise ValueError("need_da=False 且未提供真实 2D Zp 时，必须显式传入 tk_pad")
            assert isinstance(Zp, torch.Tensor)
            assert Zp.shape[1] == H
            tk_pad = Zp.shape[0]
        else:
            assert tk_pad >= 0
    assert pos.dtype in (torch.int32, torch.int64)
    assert isinstance(dY, torch.Tensor) and isinstance(a, torch.Tensor)
    assert pos.device == Zp.device == a.device == dY.device
    assert a.shape == pos.shape
    assert pos.is_contiguous() and a.is_contiguous() and dY.is_contiguous()
    assert dY.is_floating_point()

    if T == 0 or H == 0:
        da = torch.zeros_like(a) if need_da else None
        dZp = torch.zeros((tk_pad, H), dtype=Zp.dtype, device=Zp.device) if need_dzp else None
        return dZp, da

    da = torch.empty_like(a) # 全量覆写 用empty可以省赋0和写显存带宽
    if not full_cover:
        dZp = torch.zeros((tk_pad, H), dtype=Zp.dtype, device=Zp.device) if need_dzp else da # 避免不使用dZp梯度的时候显存占用
    else:
        dZp = torch.empty((tk_pad, H), dtype=Zp.dtype, device=Zp.device) if need_dzp else da

    if block_h is None:
        block_h = min(256, triton.next_power_of_2(H))
    if block_k is None:
        block_k = triton.next_power_of_2(K)
    if num_warps is None:
        num_warps = 4

    kernel_combine_backward[(T, )](
        Zp, pos, a, dY, tk_pad,
        dZp, da, K, H, NEED_DZP=need_dzp, NEED_DA=need_da, 
        BLOCK_K=block_k, BLOCK_H=block_h, num_warps=num_warps
    )
    return (dZp if need_dzp else None), (da if need_da else None)