import torch
import torch.distributed as dist

from dataclasses import dataclass

@dataclass
class EPDispatchMeta():
    send_order: torch.Tensor # [T * K] int64 按照目标rank稳定排序后源槽位下标
    inv_order: torch.Tensor # [T * K] int64 send_order的逆置换 x[send_order][inv_order] == x
    send_splits: list[int] # [ep_size] 本卡发往目标rank的槽位数
    recv_splits: list[int] # [ep_size] 本卡从源rank收到的槽位数
    total_recv: int # sum(recv_splits) 本次本地计算的总槽位数
    recv_local_eids: torch.Tensor # [total_recv] int32 发到本卡的局部专家编号 vs MEGATRONLM 方案

def build_ep_dispatch_meta(topk_ids: torch.Tensor, expert_to_rank: torch.Tensor,
                           global_to_local_eid: torch.Tensor,
                           group: dist.ProcessGroup | None = None) -> EPDispatchMeta:
    """交换切分表元数据 传输目标卡局部专家id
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

    flat_eid = topk_ids.reshape(-1).long() # int64索引访问
    dst_rank = expert_to_rank[flat_eid].long() # 目标卡号
    local_eid = global_to_local_eid[flat_eid].to(torch.int32) # 目标卡上的局部eid

    send_order = torch.argsort(dst_rank, stable=True).long() # 保证确定性
    inv_order = torch.empty_like(send_order)
    inv_order[send_order] = torch.arange(0, T * K, dtype=torch.int64, device=dev)
    send_counts = torch.bincount(dst_rank, minlength=ep_size).to(torch.int64)
    # 数据类可以记录list 这里传给nccl需要在GPU上
    
    send_splits = send_counts.tolist() # d2h
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    recv_splits = recv_counts.tolist()
    total_recv = sum(recv_splits) # 第一次元数据交换拿到分配空间大小

    recv_local_eids = torch.empty((total_recv, ), dtype=torch.int32, device=dev)
    # Invalid usage of tensors with different dtypesFound torch.int64 and  torch.int32
    send_local_eids = local_eid.index_select(0, send_order).contiguous() # 相比高级索引访问开销更小
    # print(
    #     f"[rank {dist.get_rank(group)}] group_size={dist.get_world_size(group)}, "
    #     f"len(send_splits)={len(send_splits)}, len(recv_splits)={len(recv_splits)}, "
    #     f"send_splits={send_splits}, recv_splits={recv_splits}",
    #     flush=True,
    # )

    dist.all_to_all_single(recv_local_eids, send_local_eids, 
                           input_split_sizes=send_splits, output_split_sizes=recv_splits, 
                           group=group)
    return EPDispatchMeta(
        send_order=send_order,
        inv_order=inv_order,
        send_splits=send_splits,
        recv_splits=recv_splits,
        total_recv=total_recv,
        recv_local_eids=recv_local_eids,
    )

class EPAllToAllFunction(torch.autograd.Function):
    """支持前向后向变长通信算子"""
    @staticmethod
    def forward(ctx, send_tensor, send_splits, recv_splits, group):
        """前向 send_splits recv_splits在CPU端
        output: recv_tensor"""
        if send_tensor.device.type != "cuda":
            raise ValueError(f"发送张量不在GPU上")

        if send_tensor.ndim < 1:
            raise ValueError(f"输入tensor退化成0D标量")
        
        if send_tensor.shape[0] != sum(send_splits):
            raise ValueError(f"send_tensor维度错误")

        # save_for_backward只能存储tensor
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.group = group
        total_recv_slots = sum(recv_splits)
        recv_tensor = torch.empty((total_recv_slots, *send_tensor.shape[1:]), 
                                  dtype=send_tensor.dtype, device=send_tensor.device)
        send_c = send_tensor.contiguous()
        dist.all_to_all_single(recv_tensor, send_c, 
                               input_split_sizes=send_splits,
                               output_split_sizes=recv_splits, group=group)
        return recv_tensor

    @staticmethod
    def backward(ctx, grad_output):
        send_splits = ctx.send_splits
        recv_splits = ctx.recv_splits
        group = ctx.group
        total_send_slots = sum(send_splits)
        send_grad = torch.empty((total_send_slots, *grad_output.shape[1:]), 
                                dtype=grad_output.dtype, device=grad_output.device)
        # 反向传入grad张量未必内存连续 传入nccl会报错
        grad_c = grad_output.contiguous()
        dist.all_to_all_single(send_grad, grad_c, 
                               output_split_sizes=send_splits,
                               input_split_sizes=recv_splits, group=group)
        return send_grad, None, None, None

def ep_dispatch(x_slots: torch.Tensor, meta: EPDispatchMeta, 
                group: dist.ProcessGroup = None):
    """外层dispatch调用入口 dispatch和combine共用一个底层自动求导算子
    input: x_slots[T * K, H] mata 元数据
    output: [total_recv, H]"""
    x_sorted = x_slots.index_select(0, meta.send_order)
    return EPAllToAllFunction.apply(x_sorted, meta.send_splits, meta.recv_splits,
                                    group)

def ep_combine(y_recv: torch.Tensor, meta: EPDispatchMeta,
               group: dist.ProcessGroup = None):
    """外层combine调用入口
    input: y_recv[total_recv, H] meta 元数据
    output: y_send[T * K, H]"""
    y_sorted = EPAllToAllFunction.apply(y_recv, meta.recv_splits, meta.send_splits,
                                        group)
    y_send = y_sorted.index_select(0, meta.inv_order)
    return y_send