import torch

def combine_backward_autograd(Zp: torch.Tensor, pos: torch.Tensor,
                              a: torch.Tensor, dY: torch.Tensor):
    """
    input: Zp[tk_pad, H], pos[T, K], a[T, K], dY[T, H]
    output: dZp: float32, da: float32
    """
    H = Zp.shape[-1]
    z = Zp[pos].to(torch.float32)
    w = a.to(torch.float32)
    z_ = z.detach().requires_grad_(True)
    w_ = w.detach().requires_grad_(True)
    dZp = torch.zeros_like(Zp, dtype=torch.float32) 
    # index_add_要求source和结果类型一致
    
    with torch.enable_grad():
        y = (z_ * w_[:, :, None]).sum(dim=1)
    y.backward(dY.to(torch.float32))
    dZp.index_add_(dim=0, index=pos.reshape(-1).to(torch.int64), 
                   source=z_.grad.reshape(-1, H))
    return dZp, w_.grad

def combine_backward_closed_form(Zp: torch.Tensor, pos: torch.Tensor,
                                 a: torch.Tensor, dY: torch.Tensor):
    """
    手推实现反向求导
    torch.index_add_()
    """
    H = Zp.shape[-1]
    dY = dY.to(torch.float32)

    dZp = torch.zeros_like(Zp, dtype=torch.float32)
    dz = dY[:, None, :] * a[:, :, None].to(torch.float32)
    dZp.index_add_(dim=0, index=pos.reshape(-1).to(torch.int64), 
                   source=dz.reshape(-1, H))

    da = (dY[:, None, :] * Zp[pos].to(torch.float32)).sum(dim=-1)

    return dZp, da

def combine_backward_oracle(z: torch.Tensor,
                            a: torch.Tensor, dY: torch.Tensor):
    """float64 高精度reference"""
    dY = dY.to(torch.float64)

    dz = dY[:, None, :] * a[:, :, None].to(torch.float64)
    da = (dY[:, None, :] * z.to(torch.float64)).sum(dim=-1)

    return dz, da