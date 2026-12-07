"""
PermuteFunction(torch.autograd.Function)就是桥接
它向PyTorch注册一条新规则——前向计算时请调permute_rows
反向求导拿到dXp时调permute_backward
"""
import torch

from ops.triton.permute_backward import permute_backward
from ops.triton.permute import permute_rows

class PermuteFunction(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, perm: torch.Tensor, pos: torch.Tensor, K: int):
        """input: X[T, H] perm[tk_pad] output: Xp[tk_pad, H]"""
        assert perm.requires_grad == False, f"perm不应该求梯度"
        assert pos.requires_grad == False, f"pos不应该求梯度"
        # AttributeError: 'int' object has no attribute 'requires_grad'
        assert K > 0
        Xp = permute_rows(x, perm, K)
        return Xp
    @staticmethod
    def setup_context(ctx, inputs, output):
        x, perm, pos, K = inputs
        ctx.x_dtype = x.dtype
        ctx.save_for_backward(pos)
    @staticmethod
    @torch.autograd.function.once_differentiable    
    def backward(ctx, dXp):
        if not ctx.needs_input_grad[0]:
            return (None, None, None, None)
        # assert dXp.dtype == ctx.x_dtype
        assert dXp.is_floating_point()
        pos, = ctx.saved_tensors # 元组需要解包
        pos, dXp = pos.contiguous(), dXp.contiguous()
        dx = permute_backward(dXp, pos)
        return (dx, None, None, None)
    
def permute(x: torch.Tensor, perm: torch.Tensor, pos:torch.Tensor, K: int):
    return PermuteFunction.apply(x, perm, pos, K)