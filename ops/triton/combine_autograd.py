"""
CombineFunction(torch.autograd.Function)就是桥接
它向PyTorch注册一条新规则——前向计算时请调combine_tokens
反向求导拿到dY时调combine_backward
"""
import torch

from ops.triton.combine_backward import combine_backward
from ops.triton.combine import combine_tokens_v2

class CombineFunction(torch.autograd.Function):
    @staticmethod
    def forward(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor):
        assert pos.requires_grad is False, "pos不能求导梯度"
        Y = combine_tokens_v2(Zp, pos, a, check_pos=False) # 关闭每层导致D2H检查
        return Y
    
    @staticmethod
    def setup_context(ctx, inputs, output):
        Zp, pos, a = inputs
        ctx.zp_dtype = Zp.dtype
        ctx.zp_device = Zp.device
        ctx.tk_pad = Zp.shape[0]
        if ctx.needs_input_grad[2]: # need_da为True才需要保存
            ctx.save_for_backward(Zp, pos, a)
            ctx.saved_zp = True
        else:
            ctx.save_for_backward(pos, a)
            ctx.saved_zp = False
    
    @staticmethod# 装饰器顺序从下向上包裹 接受函数 变成静态方法描述符
    @torch.autograd.function.once_differentiable 
    # 接受函数并包上禁止二阶导 此处只有一阶导算子 二阶导必须报错
    def backward(ctx, dY):
        # assert dY.dtype == ctx.zp_dtype 这里上游传回来的dY可能是fp32 混合精度训练可能会报错
        assert dY.is_floating_point() # 保留dY的精度 算子中用fp32进行计算
        need_da, need_dzp = ctx.needs_input_grad[2], ctx.needs_input_grad[0]
        if not (need_da or need_dzp):
            return (None, None, None) # 内存拷贝也有成本需要更提前
        
        if not dY.is_contiguous():
            dY = dY.contiguous()
        if ctx.saved_zp:
            Zp, pos, a = ctx.saved_tensors # 调用combine_backward需要加一个contiguous避免下游报错
        else:
            pos, a = ctx.saved_tensors
            Zp = torch.empty(0, dtype=ctx.zp_dtype, device=ctx.zp_device) # 不传真实大小省显存
        Zp, pos, a = Zp.contiguous(), pos.contiguous(), a.contiguous()
        dZp, da = combine_backward(Zp, pos, a, dY, tk_pad=ctx.tk_pad,
                                   need_da=need_da,
                                   need_dzp=need_dzp)
        return (dZp, None, da) # 梯度输出必须数量对齐输入数量

def combine(Zp, pos, a):
    return CombineFunction.apply(Zp, pos, a)