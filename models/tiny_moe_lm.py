import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

from adapters.moe_train_layer import TritonMoELayer, RefMoELayer

@dataclass
class TinyMoEConfig:
    vocab_size: int = 512
    max_seq_len: int = 256
    n_layers: int = 2
    hidden_size: int = 256
    intermediate_size: int = 512
    n_heads: int = 4

    num_experts: int = 8
    top_k: int = 2
    norm_topk_prob: bool = False
    block_size: int = 16

    moe_backend: str = "triton"
    aux_loss_coef: float = 0.01

    dtype: torch.dtype = torch.float32
    device: torch.device | None = None

    use_grouped_mm: bool = False # _grouped_mm 加速
    grouped_mm_backend: str = "triton"

class AttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, max_seq_len: int, 
                n_heads: int,
                 device: torch.device, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.to(device=device) # 数 layers.0.attn.qkv.weight 不在cuda上: cpu

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        B, S = x.shape[:2]
        q, k, v = torch.split(self.qkv(x), self.hidden_size, dim=-1)
        head_dim = self.hidden_size // self.n_heads
        q = q.view(B, S, self.n_heads, head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, S, self.hidden_size)
        return self.o_proj(out)

class TinyMoEBlock(nn.Module):
    def __init__(self, config: TinyMoEConfig, *args, **kwargs): 
        # 在MoEBlock层面直接传整个网络的config是好还是坏
        super().__init__(*args, **kwargs)
        self.config = config

        self.attn = AttentionBlock(config.hidden_size, config.max_seq_len, 
                                   config.n_heads, config.device)
        self.MoELayer = (TritonMoELayer(config.num_experts, config.hidden_size, 
                                        config.intermediate_size, config.top_k,
                                        config.norm_topk_prob, config.dtype, config.device,
                                        config.block_size, use_grouped_mm=config.use_grouped_mm,
                                        grouped_mm_backend=config.grouped_mm_backend) 
                                        if config.moe_backend == "triton"
                                        else RefMoELayer(config.num_experts, config.hidden_size, 
                                                         config.intermediate_size, config.top_k,
                                                         config.norm_topk_prob, config.dtype, config.device))
        self.norm1 = nn.RMSNorm(config.hidden_size, device=config.device, dtype=config.dtype)
        self.norm2 = nn.RMSNorm(config.hidden_size, device=config.device, dtype=config.dtype)

        self.to(device=config.device) 

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        """单层attn+moe"""
        x = x + self.attn(self.norm1(x))
        moe_out, aux_loss, stats = self.MoELayer(self.norm2(x), attention_mask=attention_mask)
        x = x + moe_out
        return x, aux_loss, stats

class TinyMoELM(nn.Module):
    def __init__(self, config: TinyMoEConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_layers = config.n_layers
        self.aux_alpha = config.aux_loss_coef
        
        self.layers = nn.ModuleList([TinyMoEBlock(config) for _ in range(config.n_layers)])
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_size)

        self.to(device=config.device, dtype=config.dtype) 

    def forward(self, input_ids: torch.Tensor, target: torch.Tensor | None = None, 
                attention_mask: torch.Tensor | None = None):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        aux_total_loss = torch.zeros((), dtype=torch.float32, device=x.device)
        stats_ls = []

        for layer in self.layers:
            x, aux_loss, stats = layer(x, attention_mask=attention_mask)
            aux_total_loss = aux_total_loss + aux_loss
            stats_ls.append(stats)

        aux_total_loss = aux_total_loss / len(self.layers)

        output = self.lm_head(self.norm(x))
        loss = None

        if target is not None:
            loss_ce = F.cross_entropy(output.reshape(-1, output.size(-1)).float(), 
                                      target.reshape(-1), ignore_index=-100)
            
            loss = self.aux_alpha * aux_total_loss + loss_ce
        return output, loss, aux_total_loss, stats_ls