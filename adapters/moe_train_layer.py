from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from dataclasses import dataclass

from ops.triton.pipeline import GpuLayout, build_gpu_layout
from ops.triton.combine_autograd import CombineFunction, combine
from ops.triton.permute_autograd import PermuteFunction, permute
from ops.triton.grouped_gemm import triton_grouped_mm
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
                 block_size: int = 16, use_grouped_mm: bool = False,
                 grouped_mm_backend: str = "triton"):
        """优化升级: 增加grouped_mm选项 用一次kernel发射代替num_experts循环发射"""
        super().__init__()
        self.num_experts = num_experts
        self.topk = K
        self.H = H
        self.block_size = block_size
        self.norm_topk_prob = norm_topk_prob
        self.use_grouped_mm = use_grouped_mm
        
        if use_grouped_mm:
            self.gate = nn.Linear(H, num_experts, bias=False, dtype=dtype, device=device)
            self.experts = GroupedExpertsMLP(num_experts, H, I, dtype=dtype, 
                                             device=device, backend=grouped_mm_backend)
        else: 
            self.MoE = MoEReference(num_experts, H, I, K, 
                                    norm_topk_prob, dtype, device)
        # state_dict不会对共享子块去重 如果router和experts在init中定义会重复记录
        # self.router = self.MoE.gate
        # self.experts = self.MoE.experts

    @torch.no_grad()
    def load_from_ref(self, ref_layer: RefMoELayer):
        # 直接赋值会导致两个模型共享一个grad
        if self.use_grouped_mm:
            self.gate.weight.copy_(ref_layer.MoE.gate.weight)
            self.experts.load_from_experts_mlp(ref_layer.MoE.experts)
        else:
            self.load_state_dict(ref_layer.state_dict())
        
    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        """(x: [B, S, H], attention_mask=None) -> (y: [B, S, H], aux_loss, stats)"""
        B = x.shape[0]
        x = x.reshape(-1, self.H)
        gate = self.gate if self.use_grouped_mm else self.MoE.gate
        logits = gate(x).float() # [t, e]
        probs = F.softmax(logits, dim=-1, dtype=torch.float32) # [t, e]
        weights, topk_ids = torch.topk(probs, self.topk, -1)
        if self.norm_topk_prob: # topk加和等于1
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9) # 设置下限防止除0

        aux_loss, counts = compute_aux_loss(logits, topk_ids, self.num_experts, 
                                            attention_mask)

        # 只拿layout 这里造成了Xp的浪费 Xp为了进入计算图必须在这里计算出来，而非通过kernel侧计算
        # 优化目标: 减少显存浪费 减少多余的kernel_permute_rows
        if self.use_grouped_mm:
            layout = build_gpu_layout(topk_ids, self.block_size, self.num_experts)
            Xp = permute(x, layout.perm, layout.pos, self.topk)
            Zp = self.experts(Xp, layout)
        else:
            layout = build_gpu_layout(topk_ids, self.block_size, self.num_experts)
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

class GroupedExpertsMLP(nn.Module):
    """
    motivation: 1、瓶颈在CPU发射与主机同步
                2、矩阵乘因为for e in range(self.num_experts)被打散成16份
                    aten::mm = 614 calls cuda_kernels = 2920
                    权重更新全部被拆成16份
                3、aten::copy_ = 780 calls 占用耗时125ms(38.92%) GPU计算 2.75ms
                   小权重在autocast下逐个转成bf16; 每层末尾都要torch.cat不同专家回Zp
                4、d2h_copies = 4 offs从layout中取出的时候同步回来 
                   服务于后面的切片不同专家输入   
    """
    def __init__(self, num_experts: int, H: int, I: int, 
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | None = None, backend: str = "triton"):
        super().__init__()
        self.num_experts = num_experts
        self.H = H
        self.I = I
        self.backend = backend

        factory_set = {"dtype": dtype, "device": device}
        self.w_gate_up = nn.Parameter(torch.empty(num_experts, H, I * 2, **factory_set), requires_grad=True)
        self.w_down = nn.Parameter(torch.empty(num_experts, I, H, **factory_set), requires_grad=True)

        self.reset_parameters()

    def reset_parameters(self):
        """初始化参数"""
        bound_in = 1.0 / math.sqrt(self.H)
        bound_down = 1.0 / math.sqrt(self.I)
        nn.init.uniform_(self.w_gate_up, -bound_in, bound_in)
        nn.init.uniform_(self.w_down, -bound_down, bound_down)

    @torch.no_grad()
    def load_from_experts_mlp(self, ref_experts) -> None:
        assert len(ref_experts.experts) == self.num_experts
        for e, exp in enumerate(ref_experts.experts):
            self.w_gate_up[e, :, :self.I].copy_(exp.gate.weight.T) # 约定返回前I个维度是gate
            self.w_gate_up[e, :, self.I:].copy_(exp.up.weight.T)
            self.w_down[e].copy_(exp.experts_mlp_2.weight.T)

    def forward(self, Xp: torch.Tensor, layout: GpuLayout) -> torch.Tensor:
        """
        _grouped_mm一次kernel计算2D*3D 无需多次kernel启动
        对应的是切片 for循环进入ExpertsMLP
        start = 0 if e == 0 else offs[e - 1], end = offs[e]
        out[start:end] = A[start:end] @ B[e]
        """
        # _grouped_mm不支持autocast RuntimeError: expected mat1 and mat2 to have the same dtype
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else Xp.dtype
        )

        w_gate_up = self.w_gate_up.to(dtype=compute_dtype) # 原地覆盖会导致nn.parameter属性丢失 变成tensor
        Xp = Xp.to(dtype=compute_dtype)
        w_down = self.w_down.to(dtype=compute_dtype)

        if self.backend == "torch":
            offs = layout.offsets
            if offs.numel() == self.num_experts + 1:
                offs = offs[1:]
            offs = offs.to(dtype=torch.int32)

            elem_bytes = Xp.element_size()
            assert (self.H * elem_bytes) % 16 == 0 and (self.I * elem_bytes) % 16 == 0,(
                f"torch._grouped_mm 要求 H/I 行步长为 16 字节倍数," 
                f"got H={self.H}, I={self.I}, dtype={compute_dtype}"
            )

            major, _ = torch.cuda.get_device_capability(Xp.device)
            if major >= 9:
                g, u = torch._grouped_mm(Xp, w_gate_up, offs=offs).chunk(2, dim=-1)
                return torch._grouped_mm(u * F.silu(g), w_down, offs=offs)

            # SM8x（A40/4090）绕开 PyTorch _grouped_mm 每次前反向 D2H 的静默退化：
            # 每层仅前向做 1 次 D2H（整步 4 次，反向切片 autograd 为 0 次 D2H）
            offs_cpu = offs.cpu().tolist()
            outs = []
            prev = 0
            for e, end in enumerate(offs_cpu):
                if end > prev:
                    g, u = (Xp[prev:end] @ w_gate_up[e]).chunk(2, dim=-1)
                    outs.append((u * F.silu(g)) @ w_down[e])
                    prev = end
            return torch.cat(outs, dim=0)

        else: # "triton"
            g, u = triton_grouped_mm(
                Xp, w_gate_up,
                layout.block_to_expert, layout.offsets, layout.tk_pad, layout.block_size,
            ).chunk(2, dim=-1)
            return triton_grouped_mm(
                u * F.silu(g), w_down,
                layout.block_to_expert, layout.offsets, layout.tk_pad, layout.block_size,
            )