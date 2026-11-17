import torch

from reference.layout_padded import layout
def permute_rows(X: torch.Tensor, L: layout) -> torch.Tensor:
    """X[T, H] -> X[tk_pad, H]"""
    T, H = X.shape
    K = L.pos.shape[1]
    out = torch.zeros((int(L.tk_pad), H), dtype=X.dtype, device=X.device)
    mask = L.perm < T * K
    out[mask] = X[L.perm[mask] // K]
    return out

def unpermute_rows(Zp: torch.Tensor, a: torch.Tensor, L: layout,
                   accum_dtype = torch.float32) -> torch.Tensor:
    """Zp[tk_pad, H] & a[T, K] -> Y[T, H]"""
    T, K = a.shape
    assert int(L.tk_pad) >= T * K, f"layout's tk_pad < TK"
    assert L.pos.shape == (T, K), f"layout's shape isn't [T, K]"
    H = Zp.shape[-1]
    # Zunp = torch.empty((T, K, H), dtype=Zp.dtype, device=Zp.device) # K 维度只会增加显存消耗
    acc = torch.zeros((T, H), dtype=accum_dtype, device=Zp.device)
    af = a.to(accum_dtype)
    for j in range(K):
        acc += af[:, j:j + 1] * Zp[L.pos[:, j]].to(accum_dtype) # 计算前转精度 输入精度VS计算精度
    return acc.to(Zp.dtype)
    