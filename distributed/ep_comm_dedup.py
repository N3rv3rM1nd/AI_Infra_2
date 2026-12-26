from __future__ import annotations

import torch
import torch.distributed as dist

from distributed.ep_comm import EPAllToAllFunction

from dataclasses import dataclass

@dataclass
class EPDedupMeta:
    # slots元数据
    slot_send_order: torch.Tensor # [T * K] int64
    slot_inv_order: torch.Tensor # [T * K]
    slot_send_splits: list[int] # [ep_size]
    slot_recv_splits: list[int] # [ep_size]
    total_slot_recv: int
    recv_local_eids: torch.Tensor # [total_slot_recv] int32

    # token去重元数据
    send_tok_ids: torch.Tensor # [U_send]
    tok_send_splits: list[int] # [ep_size]
    tok_recv_splits: list[int] # [ep_size]
    total_tok_recv: int
    recv_slot_to_unique: torch.Tensor # [total_slot_recv] int64 [0, U_recv) 收到槽位对应哪个去重token
    recv_weights: torch.Tensor | None # [total_slot_recv] float32

def build_ep_dedup_meta(topk_ids: torch.Tensor, expert_to_rank: torch.Tensor,
                        global_to_local_eid: torch.Tensor,
                        topk_weights: torch.Tensor | None = None,
                        group: dist.ProcessGroup | None = None) -> EPDedupMeta:
    """
    交换切分表元数据 传输目标卡局部专家id
    topk_ids: 全局物理专家ID [T, K] 不同于router输出 在EPLB下经过重映射可能有两个专家号代表同一个
    expert_to_rank: 每个专家归属rank [E_phy]
    global_to_local_eid: 每个专家在目标卡上的局部编号 [E_phy]
    """
    if not dist.is_initialized():
        raise ValueError(f"dist未正常初始化")

    dev = topk_ids.device
    if expert_to_rank.device != dev or global_to_local_eid.device != dev:
        raise ValueError(f"传入参数未在同一设备上")

    if expert_to_rank.shape != global_to_local_eid.shape:
        raise ValueError(f"expert_to_rank与global_to_local_eid维度不同")

    T, K = topk_ids.shape
    ep_size = dist.get_world_size(group) # 卡数而非ep_phy

    flat_eid = topk_ids.reshape(-1).long()
    dst_rank = expert_to_rank[flat_eid].long()
    local_eid = global_to_local_eid[flat_eid].to(torch.int32)

    slot_send_order = torch.argsort(dst_rank, stable=True).long()
    slot_inv_order = torch.empty_like(slot_send_order)
    slot_inv_order[slot_send_order] = torch.arange(0, T * K, dtype=torch.int64, device=dev)
    slot_send_counts = torch.bincount(dst_rank, minlength=ep_size).to(torch.int64)

    dst_rank_2D = dst_rank.view(T, K)
    ranks = torch.arange(0, ep_size, device=dev, dtype=torch.int64)[:, None, None]
    hit = (dst_rank_2D.unsqueeze(0) == ranks).any(dim=-1) 
    # [1, T, K] == [ep_size, 1, 1] -> K个候选中有无一个是目标rank -> [ep_szie, T] 每张卡对应每个token的bool
    tok_send_counts = hit.sum(dim=1).to(torch.int64)
    # 按rank排序发送的token的eid
    send_tok_ids = torch.nonzero(hit, as_tuple=False)[:, 1] .contiguous()

    # 计算复原重复的token序列 slot_local_uid
    local_uid_table = hit.to(torch.int64).cumsum(dim=1) - 1 
    # 每个rank下对去重后的token计算下标
    tok_idx_flat = torch.arange(0, T, device=dev).repeat_interleave(K)
    slot_local_uid = local_uid_table[dst_rank, tok_idx_flat].to(torch.int32)
    # [T * K]每个slot在目标卡的局部序号

    # 第一次元数据交换
    double_send = torch.stack([slot_send_counts, tok_send_counts], dim=1).contiguous()
    double_recv = torch.empty_like(double_send)
    dist.all_to_all_single(double_recv, double_send, group=group)

    slot_recv_counts = double_recv[:, 0]  # [ep_size]
    tok_recv_counts = double_recv[:, 1]   # [ep_size]

    # 减少d2h同步次数
    slot_send_splits, tok_send_splits = double_send.t().tolist()
    slot_recv_splits, tok_recv_splits = double_recv.t().tolist()
    total_slot_recv = sum(slot_recv_splits)
    total_tok_recv = sum(tok_recv_splits)

    # 第二次token数据交换
    send_slot_meta = torch.stack(
        [local_eid.to(torch.int32), slot_local_uid.to(torch.int32)],
        dim=1,
    ).index_select(0, slot_send_order).contiguous()
    recv_slot_meta = torch.empty((total_slot_recv, 2), dtype=torch.int32, device=dev)
    dist.all_to_all_single(
        recv_slot_meta,
        send_slot_meta,
        output_split_sizes=slot_recv_splits,
        input_split_sizes=slot_send_splits,
        group=group,
    )
    recv_local_eids = recv_slot_meta[:, 0].contiguous()   
    recv_slot_local_uid = recv_slot_meta[:, 1]
    # 计算每个去重token累加数
    tok_recv_offsets = torch.cumsum(tok_recv_counts, dim=0) - tok_recv_counts  # [ep_size] int64
    # 计算恢复重复token每个slot累加数
    # 不传output_size可能会引起一次隐式d2h
    slot_base_offsets = torch.repeat_interleave(tok_recv_offsets, slot_recv_counts, output_size=total_slot_recv)  # [total_slot_recv] int64
    recv_slot_to_unique = recv_slot_local_uid.long() + slot_base_offsets  # [total_slot_recv] int64

    recv_weights: torch.Tensor | None = None
    if topk_weights is not None:
        if topk_weights.shape != topk_ids.shape or topk_weights.device != dev:
            raise ValueError("topk_weights 的形状或设备与 topk_ids 不一致")
        send_weights = topk_weights.reshape(-1).to(torch.float32).index_select(0, slot_send_order).contiguous()
        recv_weights = torch.empty((total_slot_recv, ), dtype=torch.float32, device=dev)
        dist.all_to_all_single(
            recv_weights,
            send_weights,
            output_split_sizes=slot_recv_splits,
            input_split_sizes=slot_send_splits,
            group=group,
        )

    return EPDedupMeta(
        slot_send_order=slot_send_order,
        slot_inv_order=slot_inv_order,
        slot_send_splits=slot_send_splits,
        slot_recv_splits=slot_recv_splits,
        total_slot_recv=total_slot_recv,
        recv_local_eids=recv_local_eids,
        send_tok_ids=send_tok_ids,
        tok_send_splits=tok_send_splits,
        tok_recv_splits=tok_recv_splits,
        total_tok_recv=total_tok_recv,
        recv_slot_to_unique=recv_slot_to_unique,
        recv_weights=recv_weights,
    )

def ep_dispatch_dedup(x: torch.Tensor, meta: EPDedupMeta, 
                      group: dist.ProcessGroup = None) -> torch.Tensor:
    """去重并传给多卡 收回结果后展开回slot带重结果
    [total_tok_recv, H] -> [total_slot_recv, H]"""
    x_unique_send = x.index_select(0, meta.send_tok_ids)
    x_unique_recv = EPAllToAllFunction.apply(x_unique_send, meta.tok_send_splits,
                                             meta.tok_recv_splits, group)
    # [total_tok_recv, H] -> [total_slot_recv, H]
    return x_unique_recv.index_select(0, meta.recv_slot_to_unique) 

def ep_combine_slot_from_dedup(y_recv: torch.Tensor, meta: EPDedupMeta,
                               group: dist.ProcessGroup = None) -> torch.Tensor:
    """多卡传回源卡 Route B回程保证Batch-Invariant不进行去重
    [total_slot_recv, H] -> [T * K, H]"""
    y_sorted = EPAllToAllFunction.apply(y_recv, meta.slot_recv_splits,
                                        meta.slot_send_splits, group)
    # [total_slot_recv, H] -> [T * K, H]
    y_send = y_sorted.index_select(0, meta.slot_inv_order)
    return y_send

def ep_combine_prereduce(y_recv: torch.Tensor, meta: EPDedupMeta,
                         num_tokens: int, group: dist.ProcessGroup = None) -> torch.Tensor:
    """多卡传回源卡 Route C回程也去重 批次不变性失去 在目标卡归约顺序不确定
    [total_slot_recv, H] * [total_slot_recv, 1]
    [total_slot_recv, H] -> [total_tok_recv, H]
    [total_tok_recv, H] / [U_send, H] -> [T, H]
    """
    if meta.recv_weights is None: 
        raise ValueError("Route C 需要提供 topk_weights")
    
    H = y_recv.shape[-1]
    dev = y_recv.device
    # [total_slot_recv, H] * [total_slot_recv, 1]
    y_weighted = y_recv.float() * meta.recv_weights.unsqueeze(-1) 
    # [total_slot_recv, H] -> [total_tok_recv, H]
    y_unique_recv = torch.zeros((meta.total_tok_recv, H), 
                           dtype=torch.float32, 
                           device=dev).index_add(0, meta.recv_slot_to_unique, y_weighted).to(y_recv.dtype)
    y_unique_back = EPAllToAllFunction.apply(y_unique_recv, meta.tok_recv_splits,
                                             meta.tok_send_splits, group)
    # [total_tok_recv, H] / [U_send, H] -> [T, H]
    y_T_back = torch.zeros((num_tokens, H), dtype=torch.float32, device=dev)
    return y_T_back.index_add(0, meta.send_tok_ids, y_unique_back.float()).to(y_recv.dtype)