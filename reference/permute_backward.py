import torch

def permute_backward_autograd(dXp: torch.Tensor, perm: torch.Tensor, T: int,
                              K: int) -> torch.Tensor:
    """只用前向 perm 建计算图再让 PyTorch 自动求导, 不与 kernel 共用 pos 逻辑"""
    H = dXp.shape[1]
    X = torch.zeros((T, H), dtype=torch.float32, device=dXp.device, requires_grad=True)
    valid = perm < T * K
    src_t = torch.where(valid, perm // K, torch.zeros_like(perm)).long()
    Xp = torch.where(valid[:, None], X.index_select(0, src_t), 0.0)
    (dX,) = torch.autograd.grad(Xp, X, dXp.to(torch.float32))
    return dX

def permute_backward_oracle(dXp: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """fp64参考"""
    return dXp[pos.long()].to(torch.float64).sum(dim=1)
