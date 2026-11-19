import torch

from dataclasses import dataclass

@dataclass
class layout:
    counts: torch.Tensor
    counts_aligned: torch.Tensor
    offsets: torch.Tensor
    perm: torch.Tensor
    pos: torch.Tensor
    block_to_expert: torch.Tensor
    tk_pad: torch.Tensor
    # 之前B只存在于调用方与测试参数里, 数组自己不带这个信息, 没法自校验
    block_size: int

def _self_check(L: layout, num_experts: int) -> None:
    """让"数组与B不自洽"当场报错, 而不是等到数值对比时才暴露."""
    B = L.block_size
    T, K = L.pos.shape
    TK = T * K
    assert B >= 1, f"block_size must be >= 1, got {B}"

    for name in ("counts", "counts_aligned", "offsets", "perm", "pos", "block_to_expert"):
        t = getattr(L, name)
        assert t.dtype == torch.int32, f"{name} must be int32, got {t.dtype}"

    assert L.counts.numel() == num_experts, "counts的长度必须等于num_experts"
    assert int(L.counts.sum()) == TK, "sum(counts)必须等于T乘K"
    assert bool((L.counts_aligned % B == 0).all()), "counts_aligned必须是B的倍数"
    assert int(L.counts_aligned.sum()) == int(L.tk_pad), "sum(counts_aligned)必须等于tk_pad"

    assert int(L.offsets[0]) == 0 and int(L.offsets[-1]) == int(L.tk_pad)
    assert bool((L.offsets[1:] - L.offsets[:-1] == L.counts_aligned).all()), "offsets的差必须等于counts_aligned"

    assert int(L.tk_pad) % B == 0, "tk_pad必须是B的倍数"
    assert L.perm.numel() == int(L.tk_pad), "perm长度必须等于tk_pad"
    assert L.block_to_expert.numel() == int(L.tk_pad) // B, "block_to_expert长度必须是tk_pad除以B"

def build_layout(
    expert_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
) -> layout:
    T = expert_ids.shape[0]
    K = expert_ids.shape[1]
    counts = torch.bincount(expert_ids.reshape(-1), minlength=num_experts).to(torch.int32) # 默认返回int64导致后面dtype错误
    # counts_aligned = [
    #     (count + block_size - 1) // block_size * block_size
    #     for count in counts
    # ] 返回非张量
    counts_aligned = ((counts + block_size - 1) // block_size) * block_size 
    offsets = torch.cat([torch.zeros(1, dtype=torch.int32, device=expert_ids.device), 
                         torch.cumsum(counts_aligned, dim=0, dtype=torch.int32)]) # cumsum默认int64
    tk_pad = offsets[-1]
    perm = torch.full((int(tk_pad),), T*K, dtype=torch.int32, device=expert_ids.device) 
    pos = torch.zeros((T, K), dtype=torch.int32, device=expert_ids.device)
    off_e = [0] * num_experts
    for t in range(T):
        for j in range(K):
            e_id = expert_ids[t][j]
            temp = offsets[e_id] + off_e[e_id]
            off_e[e_id] += 1
            perm[temp] = t * K + j
            pos[t][j] = temp
    block_to_expert = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int32), counts_aligned // block_size) #语义错误，要求的是block对应的expert索引
    # arange默认int64
    out = layout(
        counts=counts,
        counts_aligned=counts_aligned,
        offsets=offsets,
        perm=perm,
        pos=pos,
        block_to_expert=block_to_expert,
        tk_pad=tk_pad,
        block_size=block_size,
    )
    _self_check(out, num_experts)
    return out
