from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from ops.triton.pipeline import build_gpu_layout_fast
from ops.triton.combine import combine_contiguous
from ops.triton.permute_autograd import permute
from ops.triton.grouped_gemm import grouped_gemm_fwd, grouped_gemm_swiglu_fwd, triton_grouped_mm
from distributed.ep_comm import ep_combine, ep_dispatch, build_ep_dispatch_meta
from distributed.ep_comm_dedup import ep_combine_prereduce, ep_combine_slot_from_dedup, ep_dispatch_dedup, build_ep_dedup_meta

# 兼容 PyTorch 2.13+ (all_gather_single/reduce_scatter_single) 与旧版 2.x (all_gather_into_tensor/reduce_scatter_tensor)
_all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_reduce_scatter_single = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)

class EPMoELayer(nn.Module):
    def __init__(self, num_local_experts: int, hidden_size: int, intermediate_size: int, 
                 block_size: int = 16, ep_group: dist.ProcessGroup | None = None,
                 dtype: torch.dtype = torch.bfloat16, device: torch.device | None = None,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.block_size = block_size
        self.ep_group = ep_group

        factory_set = {"dtype": dtype, "device": device}
        self.w13 = nn.Parameter(torch.empty(num_local_experts, hidden_size, 2 * intermediate_size, **factory_set))
        self.w2 = nn.Parameter(torch.empty(num_local_experts, intermediate_size, hidden_size, **factory_set))

    @torch.no_grad()
    def load_from_global_weight(self, w13_global: torch.Tensor,
                                w2_global: torch.Tensor, expert_to_rank: torch.Tensor,
                                global_to_local_eid: torch.Tensor,) -> None:
        """从全局权重中加载局部权重
        input: w13_g[E_phy, H, 2I] w2[E_phy, I, H]
            expert_to_rank[E_phy] global_to_local_eid[E_phy]    
        """
        if dist.is_available(): 
            my_rank = dist.get_rank(group=self.ep_group)
        map_expert = expert_to_rank == my_rank
        global_idx = torch.nonzero(map_expert, as_tuple=False).reshape(-1)

        local_eid = global_to_local_eid[global_idx.to(global_to_local_eid.device)]
        local_eid = local_eid.to(device=self.w13.device, dtype=torch.long)

        if local_eid.numel() != self.num_local_experts:
            raise ValueError(
                f"Rank {my_rank} expected {self.num_local_experts} local experts, "
                f"got {local_eid.numel()}"
            )

        # 全局idx切片全局权重
        src_w13 = w13_global[global_idx.to(w13_global.device)].to(
            device=self.w13.device, dtype=self.w13.dtype
        )
        src_w2 = w2_global[global_idx.to(w2_global.device)].to(
            device=self.w2.device, dtype=self.w2.dtype
        )
        
        # 直接赋值会覆盖原本parameter属性
        # 加_原地修改
        self.w13.index_copy_(0, local_eid, src_w13) 
        self.w2.index_copy_(0, local_eid, src_w2)

    def _run_local_experts(self, x_recv, recv_local_eids):
        """本地专家执行
        分成两条线：推理 训练
        input: x_recv[total_recv, H] recv_local_eids[total_recv] int32
        output: y_recv[total_recv, H]
        """
        total_recv = x_recv.shape[0]
        if total_recv == 0:
            if torch.is_grad_enabled():
                zero_w = (self.w13.sum() + self.w2.sum()).to(x_recv.dtype) * 0
                return x_recv * 0 + zero_w
            return x_recv.new_empty((0, x_recv.shape[1]))

        if not torch.is_grad_enabled():
            layout = build_gpu_layout_fast(recv_local_eids.unsqueeze(1), # 接受[T, K]
                                        B=self.block_size, E=self.num_local_experts)
            h = grouped_gemm_swiglu_fwd(x_recv, self.w13, layout.block_to_expert,
                                        layout.tk_pad, self.block_size, 
                                        perm=layout.perm, top_k=1)
            z_pad = grouped_gemm_fwd(h, self.w2, layout.block_to_expert, 
                                    layout.tk_pad, self.block_size)
            y_recv = z_pad.index_select(0, layout.pos.reshape(-1).long())
            return y_recv
        else:
            layout = build_gpu_layout_fast(recv_local_eids.unsqueeze(1),
                                           B=self.block_size, E=self.num_local_experts)
            Xp = permute(x_recv, layout.perm[:layout.tk_pad], layout.pos, K=1) # d2h是必要的吗？
            gate_up = triton_grouped_mm(Xp, self.w13, layout.block_to_expert,
                                        layout.offsets, layout.tk_pad, self.block_size)
            z_up = (F.silu(gate_up[:, : self.intermediate_size]) 
                    * gate_up[:, self.intermediate_size: ])
            z_pad = triton_grouped_mm(z_up, self.w2, layout.block_to_expert,
                                      layout.offsets, layout.tk_pad, self.block_size)
            y_recv = z_pad.index_select(0, layout.pos.reshape(-1).long())
            return y_recv

    def _forward_ag_rs(self, x, topk_ids, topk_weights, 
                       expert_to_rank, global_to_local_eid):
        """all-gather reduce-scatter策略 仅用于推理基线对照 训练算子不适配且性能不占优（小EP）"""
        if torch.is_grad_enabled():
            raise NotImplementedError(f"不支持训练开启")

        ep_size = dist.get_world_size(self.ep_group) # 漏加group
        my_rank = dist.get_rank(self.ep_group)
        T, K = topk_ids.shape
        dev = x.device

        # 全量广播原始张量
        recv_x_all = torch.empty((ep_size * T, self.hidden_size), 
                                 dtype=x.dtype, device=dev)
        # 存放topk_ids topk_weights
        recv_topk_ids = torch.empty((ep_size * T, K), 
                                    dtype=topk_ids.dtype, device=topk_ids.device)
        recv_topk_weights = torch.empty((ep_size * T, K),
                                        dtype=torch.float32, device=topk_weights.device)
        # 分发到目标卡 [T, H] -> [T * ep_size, H]
        _all_gather_single(recv_x_all, x.contiguous(), group=self.ep_group)
        _all_gather_single(recv_topk_ids, topk_ids.contiguous(), group=self.ep_group)
        _all_gather_single(recv_topk_weights, topk_weights.float().contiguous(), group=self.ep_group)

        # 筛选本地槽位 反推token 计算专家
        # 计算mask筛选出本卡要计算的slot
        flat_recv_topk_ids = recv_topk_ids.reshape(-1).long()
        local_slot_idx, = torch.nonzero(expert_to_rank[flat_recv_topk_ids] == my_rank, as_tuple=True)
        local_tok_idx = local_slot_idx // K
        # recv_x_all [T_all, H] global_to_local_eid [E_phy] flat_recv_topk_ids[T_all * K] local_slot_idx [T_all * K]
        y_recv = self._run_local_experts(recv_x_all[local_tok_idx], 
                                         global_to_local_eid[flat_recv_topk_ids[local_slot_idx]].to(torch.int32))

        # FP32加权 未计算的地方保持0
        local_w = recv_topk_weights.reshape(-1)[local_slot_idx]
        y_weighted = y_recv.float() * local_w.unsqueeze(-1)
        y_partial = torch.zeros((ep_size * T, self.hidden_size), dtype=torch.float32, device=dev)
        y_partial.index_add_(0, local_tok_idx, y_weighted)
        y_partial = y_partial.to(x.dtype)

        # 跨卡求和并回到源卡切片
        y = torch.empty((T, self.hidden_size), dtype=x.dtype, device=dev)
        _reduce_scatter_single(y, y_partial, op=dist.ReduceOp.SUM, group=self.ep_group)
        return y

    def forward(self, x, topk_ids, topk_weights,
                expert_to_rank, global_to_local_eid, comm_mode = "slot"):
        """
        分发到各个卡上 并在每张卡上跑localMLP
        input: x[T, H] topk_ids[T, K], topk_weights[T, K]
               expert_to_rank[E_phy] global_to_local_eid[E_phy]
        comm_mode:
            "slot": 分发 收回都不去重
            "dedup": 分发去重 收回不去重
            "prereduce": 分发和收回都去重
            "ag_rs": 不区分哪些token发给哪些卡 在目标卡进行筛选
        """
        T, H = x.shape
        K = topk_ids.shape[1]

        if comm_mode not in ("slot", "dedup", "prereduce", "ag_rs"):
            raise ValueError(f"comm_mode非法 got {comm_mode}")
        
        if comm_mode == "slot":
            meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, 
                                      global_to_local_eid, self.ep_group)
            x_slots = x.unsqueeze(1).expand(T, K, H).reshape(T * K, H)    
            x_recv = ep_dispatch(x_slots, meta, self.ep_group)
            y_recv = self._run_local_experts(x_recv, meta.recv_local_eids)
            y_slots = ep_combine(y_recv, meta, self.ep_group)
            if torch.is_grad_enabled():
                y = (y_slots.float().contiguous().view(T, K, H) * topk_weights.float()[:, :, None]).sum(1).to(x.dtype)
                return y
            else:
                y = combine_contiguous(y_slots.contiguous().view(T, K, H), topk_weights)
                return y
        elif comm_mode == "dedup":
            meta = build_ep_dedup_meta(topk_ids, expert_to_rank, global_to_local_eid,
                                       topk_weights=None, group=self.ep_group)
            x_recv = ep_dispatch_dedup(x, meta, group=self.ep_group)
            y_recv = self._run_local_experts(x_recv, meta.recv_local_eids)
            y_slots = ep_combine_slot_from_dedup(y_recv, meta, group=self.ep_group)
            if torch.is_grad_enabled():
                y = (y_slots.float().contiguous().view(T, K, H) * topk_weights.float()[:, :, None]).sum(1).to(x.dtype)
                return y
            else:
                y = combine_contiguous(y_slots.contiguous().view(T, K, H), topk_weights)
                return y
        elif comm_mode == "prereduce":
            meta = build_ep_dedup_meta(topk_ids, expert_to_rank, global_to_local_eid,
                                        topk_weights=topk_weights, group=self.ep_group)
            x_recv = ep_dispatch_dedup(x, meta, group=self.ep_group)
            y_recv = self._run_local_experts(x_recv, meta.recv_local_eids)
            y = ep_combine_prereduce(y_recv, meta, T, group=self.ep_group)
            return y
        elif comm_mode == "ag_rs":
            return self._forward_ag_rs(x, topk_ids, topk_weights, expert_to_rank, global_to_local_eid)