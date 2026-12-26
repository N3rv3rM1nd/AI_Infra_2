import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

@dataclass
class EPLBPlan:
    num_logical_experts: int # E_log 模型侧定义专家数量
    num_physical_experts: int # E_phy = E_log + num_redundant 实际卡分配的专家数量（包含副本）
    ep_size: int
    phy2log: torch.Tensor # [E_phy] int64 物理槽位对应的逻辑专家
    expert_to_rank: torch.Tensor # [E_phy] int64 物理槽位对应的rank
    global_to_local_eid: torch.Tensor # [E_phy] int32 物理槽位对应的本地专家id
    log2phy: torch.Tensor # [E_log, max_replicas] 
    # int64 逻辑专家对应的物理槽位 max_replicas: 最大副本数
    logcnt: torch.Tensor # [E_log] int64 每个逻辑专家的副本数量

def replicate_experts(weight: torch.Tensor, num_phy: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    构造副本热门专家 贪心策略选择单副本均摊负载最大专家
    input: weight[E_log] num_phy
    output: phy2log[E_phy] log2phy[E_log, max(logcnt)] logcnt
    """
    E_log = weight.shape[0]
    dev = weight.device
    if num_phy < E_log:
        raise ValueError(f"逻辑专家数量大于物理专家数")
    
    phy2log = torch.zeros((num_phy, ), dtype=torch.long, device=dev)
    index = torch.arange(0, E_log, dtype=torch.long, device=dev)
    phy2log[index] = index
    logcnt = torch.full((E_log, ), 1, dtype=torch.long, device=dev)
    
    # 物理专家对应副本列数 phy2log提供行数
    ranks = torch.zeros((num_phy, ), dtype=torch.long, device=dev) 
    for i in range(E_log, num_phy):
        e = torch.argmax(weight / logcnt, dim=0)
        ranks[i] = logcnt[e]
        logcnt[e] += 1
        phy2log[i] = e

    cnt_max = int(logcnt.max().item()) # max(x)对张量操作可能会拆元素遍历
    log2phy = torch.full((E_log, cnt_max), -1, dtype=torch.long, device=dev)
    log2phy[phy2log, ranks] = torch.arange(num_phy, dtype=torch.long, device=dev)

    return (phy2log, log2phy, logcnt)

def balanced_packing(weight: torch.Tensor, num_packs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """LPT算法将物理专家均衡分配到各张卡
    input: weight[E_phy] weight_log[phy2log] / logcnt[phy2log] num_packs/ep_size
    output: expert_to_rank [E_phy] global_to_local_eid [E_phy]
    """
    E_phy = weight.shape[0]
    if E_phy % num_packs != 0:
        raise ValueError(f"E_phy不能被num_packs整除 每卡容量不均衡")

    dev = weight.device
    cap = E_phy // num_packs
    w_list = weight.detach().cpu().tolist()
    order = sorted(range(E_phy), key=w_list.__getitem__, reverse=True)

    pack_weights = [0.0] * num_packs
    pack_items = [0] * num_packs
    expert_to_rank = [0] * E_phy
    global_to_local_eid = [0] * E_phy

    for p in order:
        r = min(
            (k for k in range(num_packs) if pack_items[k] < cap),
            key=pack_weights.__getitem__,
        )
        expert_to_rank[p] = r
        global_to_local_eid[p] = pack_items[r]
        pack_items[r] += 1
        pack_weights[r] += w_list[p]

    return (
        torch.tensor(expert_to_rank, dtype=torch.int32, device=dev),
        torch.tensor(global_to_local_eid, dtype=torch.int32, device=dev),
    )

def rebalance_experts(expert_loads: torch.Tensor, ep_size: int, num_redundant: int = 0,
                      device: torch.device | None = None) -> EPLBPlan:
    """EPLB负载均衡规划总入口"""
    if expert_loads.ndim != 1:
        raise ValueError(f"expert_loads维度有误，got {expert_loads.ndim}")
    if ep_size <= 0:
        raise ValueError(f"ep_size必须为正整数，got {ep_size}")
    if num_redundant < 0:
        raise ValueError(f"无多余容量，got {num_redundant}")

    E_log = expert_loads.shape[0]
    if (E_log + num_redundant) % ep_size != 0:
        raise ValueError(f"多卡不能均匀分配")

    target_device = device if device is not None else expert_loads.device
    loads = expert_loads.detach().to(device="cpu", dtype=torch.float32) # 下游在CPU跑

    phy2log, log2phy, logcnt = replicate_experts(loads, E_log + num_redundant)
    expert_to_rank, global_to_local_eid = balanced_packing(loads[phy2log] / logcnt[phy2log], ep_size)

    return EPLBPlan(
        num_logical_experts=E_log,
        num_physical_experts=E_log + num_redundant,
        ep_size=ep_size,
        phy2log=phy2log.to(target_device),
        expert_to_rank=expert_to_rank.to(target_device),
        global_to_local_eid=global_to_local_eid.to(target_device),
        log2phy=log2phy.to(target_device),
        logcnt=logcnt.to(target_device)
    )

def remap_logical_to_physical(logical_topk_ids: torch.Tensor, plan: EPLBPlan,
                              mode: str = "round_robin") -> torch.Tensor:
    """
    在GPU上面对topk_ids从逻辑到物理转换
    input: logical_topk_ids[T, K] router输出的逻辑专家ids
           "round_robin"模式下确定性归约
    output: physical_topk_ids[T, K] 分发之后的物理专家ids
    """
    if logical_topk_ids.ndim != 2:
        raise ValueError(f"logical_topk_ids维度错误")
    T, K = logical_topk_ids.shape
    dev = logical_topk_ids.device

    # [T, K] 计算出逻辑专家对应的副本数量
    log_ids = logical_topk_ids.long()
    cnt = plan.logcnt[log_ids]
    if mode == "round_robin": 
        # [T, 1]
        tok_ids = torch.arange(T, dtype=torch.long, device=dev)[:, None]
        # 省去每个副本维护一个计数器 用纯并行取模代替排序或原子锁
        # 因为取余操作和路由统计独立 在t足够大的情况认为副本分配是均匀分布
        # [T, K]
        rep_ids = tok_ids % cnt 
        out = plan.log2phy[log_ids, rep_ids]
        return out.to(torch.int32)
    else:
        raise NotImplementedError(f"未实现多余归约策略")

# 测试用
def materialize_physical_weights(w13_logical: torch.Tensor, w2_logical: torch.Tensor,
                                 plan: EPLBPlan) -> tuple[torch.Tensor, torch.Tensor]:
    """逻辑专家权重 -> 物理专家权重"""
    if w13_logical.shape[0] != plan.num_logical_experts or w2_logical.shape[0] != plan.num_logical_experts:
        raise ValueError(f"权重第一维度不等于逻辑专家数量")

    idx13 = plan.phy2log.to(device=w13_logical.device, dtype=torch.long)
    idx2 = idx13 if w2_logical.device == w13_logical.device else idx13.to(w2_logical.device)
    return w13_logical[idx13], w2_logical[idx2]

def compute_rank_load_stats(physical_topk_ids: torch.Tensor, plan: EPLBPlan) -> dict:
    """
    路由后的物理专家号映射到目标卡号 统计每张卡处理slots数量 
    计算压测指标: imbalance_ratio = max_load / mean_load
    """
    e2r = plan.expert_to_rank.to(device=physical_topk_ids.device)
    rank_ids = e2r[physical_topk_ids.reshape(-1).long()]

    rank_loads = torch.bincount(rank_ids, minlength=plan.ep_size).tolist()
    max_load = max(rank_loads) if rank_loads else 0
    mean_load = sum(rank_loads) / plan.ep_size
    imbalance_ratio = max_load / mean_load if mean_load > 0 else 1.0

    return {
        "rank_loads": rank_loads,
        "max_load": int(max_load),
        "mean_load": float(mean_load),
        "imbalance_ratio": float(imbalance_ratio),
    }