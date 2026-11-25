"""
W4 ref: combine_gather(Zp[tk_pad, H], pos[T, K], a[T, K]) -> Y[T, H]
ref_scatter: 对照实验 combine_scatter(Zp, pos, a) -> Y
ref_oracle: 数值正确性 combine_oracle(z_logical[T, K, H], a) -> Y
"""
import torch

def combine_gather(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """combine_gather(Zp[tk_pad, H], pos[T, K], a[T, K]) -> Y[T, H]"""
    assert Zp.dim() == 2, f"Zp must be [tk_pad, H], got {tuple(Zp.shape)}"
    assert pos.dtype in (torch.int32, torch.int64), f"pos dtype={pos.dtype}"
    assert pos.device.type == "cuda"
    assert pos.device == Zp.device and a.device == Zp.device, "三个张量必须在同一张卡"
    assert a.shape == pos.shape
    assert Zp.is_floating_point() and a.is_floating_point()

    tk_pad = Zp.shape[0]
    assert (pos < tk_pad).all()
    if pos.numel() > 0:
        assert int(pos.min()) >= 0, "pos 不能为负, 负索引会安静地取到末尾"

    T, K = pos.shape
    H = Zp.shape[-1]
    if T == 0 or H == 0:
        return torch.zeros((T, H), dtype=Zp.dtype, device=Zp.device)
    
    # Z = torch.as_tensor([Zp[pos[t, k], :] for t in range(T) for k in range(K)],  
    #                     # numpy/pytorch 用pos[t, k]避免链式索引开销
    #                     dtype=Zp.dtype, device=Zp.device) # [T][K][H]
    p = pos.to(torch.long)
    Y = torch.zeros((T, H), dtype=torch.float32, device=Zp.device)
    for j in range(K): 
        x = Zp[p[:, j]].to(torch.float32)
        w = a[:, j].to(torch.float32)
        Y += w[:, None] * x # Z[:, j, :]：先物化Z再按j切片，多了一份Z中间变量 Z构造复杂度也高
    return Y.to(Zp.dtype)

def combine_scatter(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """对照实验 combine_scatter(Zp, pos, a) -> Y"""
    assert Zp.dim() == 2
    assert pos.dim() == 2 and a.shape == pos.shape
    assert Zp.device.type == "cuda" and pos.device == Zp.device and a.device == Zp.device
    assert a.is_floating_point() and Zp.is_floating_point()

    tk_pad, H = Zp.shape
    T, K = pos.shape
    if T == 0 or H == 0:
        return torch.zeros((T, H), dtype=Zp.dtype, device=Zp.device)

    p = pos.to(torch.long)
    assert int(p.min()) >= 0 and int(p.max()) < tk_pad, "pos 越界"

    W = (Zp[p].to(torch.float32) * a.to(torch.float32)[..., None]).reshape(T * K, H)
    t_idx = torch.arange(T, device=Zp.device, dtype=torch.int64).repeat_interleave(K)
    Y = torch.zeros((T, H), dtype=torch.float32, device=Zp.device)
    Y.index_add_(0, t_idx, W)   # 累加顺序由调度决定
    return Y.to(Zp.dtype)

def combine_oracle(Zp: torch.Tensor, pos: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """只管误差不保证位级相等 combine_oracle(z_logical[T, K, H], a) -> Y"""
    assert Zp.dim() == 2, f"Zp must be [tk_pad, H], got {tuple(Zp.shape)}"
    assert pos.dtype in (torch.int32, torch.int64), f"pos dtype={pos.dtype}"
    assert pos.device.type == "cuda"
    assert pos.device == Zp.device and a.device == Zp.device, "三个张量必须在同一张卡"
    assert a.shape == pos.shape

    tk_pad = Zp.shape[0]
    assert (pos < tk_pad).all()
    if pos.numel() > 0:
        assert int(pos.min()) >= 0, "pos 不能为负"

    T, K = pos.shape
    H = Zp.shape[-1]
    if T == 0 or H == 0:
        return torch.zeros((T, H), dtype=torch.float64, device=Zp.device)
    
    a = a.to(torch.float64)
    Y = torch.sum(Zp[pos.long()].to(torch.float64) * a[:, :, None], dim=1) # 计算时dtype保持默认或高精度
    return Y.to(torch.float64)