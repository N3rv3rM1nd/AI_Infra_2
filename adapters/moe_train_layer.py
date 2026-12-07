import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

from ops.triton.pipeline import organize_tokens, GpuLayout
from ops.triton.combine_autograd import CombineFunction, combine
from ops.triton.permute_autograd import PermuteFunction, permute
from reference.moe_ref import MoEReference

@dataclass
class stats_MoE:
    counts: torch.Tensor # 各个专家收到的tokens
    load_ratio: torch.Tensor # 负载监控 max(counts) / sum(counts)

def compute_aux_loss(router_logits: torch.Tensor, topk_ids: torch.Tensor, 
                     num_experts: int, attention_mask: torch.Tensor | None = None):
    """fp32精度计算辅助损失函数 L_aux = E * Σ(f_e * P_e) attention_mask: [T]"""
    t, k = topk_ids.shape[0], topk_ids.shape[-1]
    logits = router_logits.reshape(-1, num_experts).to(torch.float32)
    probs = F.softmax(logits, dim=-1, dtype=torch.float32) # [t, e]

    e_counts = torch.zeros(num_experts, dtype=torch.float32, 
                           device=router_logits.device)
    if attention_mask is not None:
        mask = attention_mask.reshape(-1).float()
        valid_tokens = mask.sum().clamp(min=1.0)

        P_e = (probs * mask.unsqueeze(-1)).sum(dim=0) / valid_tokens

        tokens_weights = mask.unsqueeze(-1).expand(-1, k).reshape(-1)
        e_counts.scatter_add_(0, topk_ids.reshape(-1), tokens_weights)
        f_e = e_counts / (valid_tokens * k)
    else: 
        num_tokens = logits.shape[0]
        P_e = probs.mean(dim=0)
        ones = torch.ones(num_tokens * k, dtype=torch.float32, device=logits.device)
        e_counts.scatter_add_(0, topk_ids.reshape(-1), ones)
        f_e = e_counts / (num_tokens * k)
    return num_experts * (P_e * f_e).sum(0), e_counts

class TritonMoELayer(nn.Module):
    """
        triton算子MoE x -> fp32_router -> softmax -> topk -> aux_loss 
                    -> organize_tokens -> PermuteFunction -> SWiGlu(经过专家MLP)
                    -> CombineFunction -> output [B, S, H]
    args:
        x: [B, S, H] 输入的向量
        attention_mask: bool | None 哪些token位置是padding的
    attribute:

    """
    def __init__(self, num_experts: int, 
                 H: int, I: int, K: int, norm_topk_prob: bool = False,
                 dtype: torch.dtype = torch.float64, device: torch.device = None,
                 block_size: int = 16):
        super().__init__()
        self.num_experts = num_experts
        self.topk = K
        self.H = H
        self.block_size = block_size
        self.norm_topk_prob = norm_topk_prob
        self.MoE = MoEReference(num_experts, H, I, K, 
                                norm_topk_prob, dtype, device)
        # state_dict不会对共享子块去重 如果router和experts在init中定义会重复记录
        # self.router = self.MoE.gate
        # self.experts = self.MoE.experts
        
    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        """(x: [B, S, H], attention_mask=None) -> (y: [B, S, H], aux_loss, stats)"""
        B = x.shape[0]
        x = x.reshape(-1, self.H)
        logits = self.MoE.gate(x).float() # [t, e]
        probs = F.softmax(logits, dim=-1, dtype=torch.float32) # [t, e]
        weights, topk_ids = torch.topk(probs, self.topk, -1)
        if self.norm_topk_prob: # topk加和等于1
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9) # 设置下限防止除0

        aux_loss, counts = compute_aux_loss(logits, topk_ids, self.num_experts, 
                                            attention_mask)

        # 只拿layout
        layout, _ = organize_tokens(topk_ids, x.detach(), 
                                    self.block_size, self.num_experts)
        offs = layout.offsets.cpu().tolist()
        tk_pad = offs[-1]
        Xp = permute(x, layout.perm[:tk_pad].contiguous(), layout.pos, self.topk)
        # Zp = self.MoE.experts(Xp, topk_ids) 
        # 两次offsetsH2D同步优化
        Zp = torch.cat(
            [self.MoE.experts.experts[e](Xp[offs[e]:offs[e + 1]])
             for e in range(self.num_experts)
             if offs[e] < offs[e + 1]]
        )
        Y = combine(Zp, layout.pos, weights)
        return (Y.reshape(B, -1, self.H), aux_loss, 
                stats_MoE(counts=counts, load_ratio=counts.max() / counts.sum().clamp(min=1e-9)))

class RefMoELayer(nn.Module):
    """TritonMoELayer的参考"""
    def __init__(self, num_experts: int, 
                H: int, I: int, K: int, norm_topk_prob: bool = False,
                dtype: torch.dtype = torch.float64, device: torch.device = None,
                ):
        super().__init__() # AttributeError: cannot assign module before Module.__init__() call
        self.num_experts = num_experts
        self.topk = K
        self.H = H
        self.norm_topk_prob = norm_topk_prob
        self.MoE = MoEReference(num_experts, H, I, K, 
                                norm_topk_prob, dtype, device)
    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        B = x.shape[0]
        y, _, ids, _, logits = self.MoE.forward_router(x.reshape(-1, self.H))
        aux_loss, counts = compute_aux_loss(logits, ids, self.num_experts, 
                                            attention_mask)
        return (y.reshape(B, -1, self.H), aux_loss, 
                stats_MoE(counts, counts.max() / counts.sum().clamp(min=1e-9)))