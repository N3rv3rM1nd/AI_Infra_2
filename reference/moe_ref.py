import torch
import torch.nn as nn
import torch.nn.functional as F

from reference.experts import ExpertsMLP
from reference.torch_combine import torch_combine

class MoEReference(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int,
                 top_k: int, norm_topk_prob: bool = False, dtype: torch.dtype = torch.float64,
                 device: torch.device = None):
        super().__init__()
        if not (0 < top_k <= num_experts):
            raise ValueError(f"top_k={top_k} must be in [1, {num_experts}]")

        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate = intermediate_size
        self.K = top_k
        self.norm_topk_prob = norm_topk_prob
        self.dtype = dtype
        self.device = device

        self.experts = ExpertsMLP(self.num_experts, hidden_size, intermediate_size)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.to(dtype=dtype, device=device)

    def forward_fixed(self, x: torch.Tensor, expert_ids: torch.Tensor, routing_weights: torch.Tensor):
        z = self.experts(x, expert_ids)
        y = torch_combine(routing_weights, z)
        return y, z

    def forward_router(self, x: torch.Tensor):
        logits = self.gate(x) # [T][K]
        probs = F.softmax(logits, dim=-1, dtype=self.dtype)
        weights, ids = torch.topk(probs, self.K, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(x.dtype)
        z = self.experts(x, ids)
        y = torch_combine(weights, z)
        return y, z, ids, weights, logits    



