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
    return layout(
        counts=counts,
        counts_aligned=counts_aligned,
        offsets=offsets,
        perm=perm,
        pos=pos,
        block_to_expert=block_to_expert,
        tk_pad=tk_pad,
    )
