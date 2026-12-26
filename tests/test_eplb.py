"""
简化版 EPLB（LPT + 冗余热专家副本）单元测试与双卡 EP=2 端到端联调（Step 3）

运行方式（先用 nvidia-smi 确认两张空闲卡，默认 1,2）：
    CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 tests/test_eplb.py
"""
from datetime import timedelta
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

from adapters.ep_moe_layer import EPMoELayer
from distributed.eplb import (
    EPLBPlan,
    compute_rank_load_stats,
    materialize_physical_weights,
    rebalance_experts,
    remap_logical_to_physical,
)
from ops.triton.combine import combine_contiguous
from ops.triton.grouped_gemm import (
    grouped_gemm_fwd,
    grouped_gemm_swiglu_fwd,
    triton_grouped_mm,
)
from ops.triton.permute_autograd import permute
from ops.triton.pipeline import build_gpu_layout_fast

def _rank0_print(msg: str) -> None:
    if dist.get_rank() == 0:
        print(msg, flush=True)

def _make_static_plan(E_log: int, ep_size: int, device: torch.device) -> EPLBPlan:
    assert E_log % ep_size == 0
    per_rank = E_log // ep_size
    eids = torch.arange(E_log, device=device, dtype=torch.int64)
    return EPLBPlan(
        num_logical_experts=E_log,
        num_physical_experts=E_log,
        ep_size=ep_size,
        phy2log=eids.clone(),
        expert_to_rank=eids // per_rank,
        global_to_local_eid=(eids % per_rank).to(torch.int32),
        log2phy=eids.unsqueeze(1),
        logcnt=torch.ones(E_log, device=device, dtype=torch.int64),
    )

def _make_zipf_routing(
    T: int, E_log: int, K: int, alpha: float, device: torch.device, seed: int
):
    """生成前几个专家极热的 Zipf 偏斜 top-k 路由（热点集中在专家 0..7，静态切分下全落 Rank 0）。"""
    gen = torch.Generator(device=device).manual_seed(seed)
    ranks = torch.arange(1, E_log + 1, device=device, dtype=torch.float32)
    base_probs = ranks.pow(-alpha)
    base_probs = base_probs / base_probs.sum()
    # 用 Gumbel-TopK 无放回按 Zipf 权重采样 K 个不重复专家
    gumbel = -torch.log(-torch.log(torch.rand((T, E_log), generator=gen, device=device).clamp(1e-6, 1 - 1e-6)))
    scores = torch.log(base_probs).unsqueeze(0) + gumbel
    top_vals, topk_ids = torch.topk(scores, K, dim=-1)
    topk_weights = F.softmax(top_vals, dim=-1)
    return topk_ids.to(torch.int32), topk_weights

@torch.no_grad()
def _single_gpu_w8_moe_infer(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_global: torch.Tensor,
    w2_global: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    T, K = topk_ids.shape
    E = w13_global.shape[0]
    layout = build_gpu_layout_fast(topk_ids, B=block_size, E=E)
    h = grouped_gemm_swiglu_fwd(
        x,
        w13_global,
        layout.block_to_expert,
        layout.tk_pad,
        block_size,
        perm=layout.perm,
        top_k=K,
    )
    z_pad = grouped_gemm_fwd(
        h, w2_global, layout.block_to_expert, layout.tk_pad, block_size
    )
    z_slots = z_pad.index_select(0, layout.pos.reshape(-1).long()).view(T, K, -1)
    return combine_contiguous(z_slots, topk_weights)


def _single_gpu_w8_moe_train(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_global: torch.Tensor,
    w2_global: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    T, K = topk_ids.shape
    E = w13_global.shape[0]
    I = w2_global.shape[1]
    layout = build_gpu_layout_fast(topk_ids, B=block_size, E=E)
    tk_pad = int(layout.tk_pad.item())
    Xp = permute(x, layout.perm[:tk_pad].contiguous(), layout.pos, K)
    gate_up = triton_grouped_mm(
        Xp, w13_global, layout.block_to_expert, layout.offsets, layout.tk_pad, block_size
    )
    h = F.silu(gate_up[:, :I]) * gate_up[:, I:]
    z_pad = triton_grouped_mm(
        h, w2_global, layout.block_to_expert, layout.offsets, layout.tk_pad, block_size
    )
    z_slots = z_pad.index_select(0, layout.pos.reshape(-1).long()).view(T, K, -1)
    return (z_slots.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)

def test_01_plan_structural_invariants(rank: int, world_size: int, device: torch.device) -> None:
    E_log = 64
    loads = torch.arange(E_log, 0, -1, dtype=torch.float32, device=device).pow(2)

    for num_redundant in (0, 8):
        E_phy = E_log + num_redundant
        plan = rebalance_experts(loads, ep_size=world_size, num_redundant=num_redundant, device=device)

        assert plan.num_logical_experts == E_log
        assert plan.num_physical_experts == E_phy
        assert plan.phy2log.shape == (E_phy,)
        assert plan.expert_to_rank.shape == (E_phy,)
        assert plan.global_to_local_eid.shape == (E_phy,)
        assert plan.global_to_local_eid.dtype == torch.int32, (
            f"global_to_local_eid 应为 int32，实际为 {plan.global_to_local_eid.dtype}"
        )
        assert plan.logcnt.shape == (E_log,)
        assert int(plan.logcnt.sum().item()) == E_phy
        assert (plan.logcnt >= 1).all()

        # 检查 log2phy <-> phy2log 双向一致性
        for e in range(E_log):
            c = int(plan.logcnt[e].item())
            valid_p = plan.log2phy[e, :c]
            assert (valid_p >= 0).all() and (valid_p < E_phy).all()
            assert (plan.phy2log[valid_p] == e).all()
            if c < plan.log2phy.shape[1]:
                assert (plan.log2phy[e, c:] == -1).all()

        # 检查每张卡容量均等且局部编号恰好为 0..E_local-1 双射
        per_rank = E_phy // world_size
        for r in range(world_size):
            idx = torch.nonzero(plan.expert_to_rank == r, as_tuple=False).reshape(-1)
            assert idx.numel() == per_rank
            local_ids = torch.sort(plan.global_to_local_eid[idx]).values
            assert torch.equal(local_ids, torch.arange(per_rank, dtype=torch.int32, device=device))

    _rank0_print("[PASS] test_01_plan_structural_invariants")

def test_02_skew_imbalance_reduction_lpt_vs_redundant(
    rank: int, world_size: int, device: torch.device
) -> None:
    """对比两类偏斜负载：多热点 Zipf（LPT 已大幅改善）与单极热专家（必须靠冗余副本拆卡）。"""
    E_log, K, T = 64, 8, 2048
    static_plan = _make_static_plan(E_log, world_size, device)

    # 场景 A: Zipf alpha=1.2（热点 0..7 集中在 Rank 0）
    ids_zipf, _ = _make_zipf_routing(T, E_log, K, alpha=1.2, device=device, seed=701)
    loads_zipf = torch.bincount(ids_zipf.reshape(-1).long(), minlength=E_log).float()

    plan_lpt = rebalance_experts(loads_zipf, ep_size=world_size, num_redundant=0, device=device)
    plan_red = rebalance_experts(loads_zipf, ep_size=world_size, num_redundant=8, device=device)

    st_static = compute_rank_load_stats(ids_zipf, static_plan)
    st_lpt = compute_rank_load_stats(remap_logical_to_physical(ids_zipf, plan_lpt), plan_lpt)
    st_red = compute_rank_load_stats(remap_logical_to_physical(ids_zipf, plan_red), plan_red)

    assert st_static["imbalance_ratio"] > 1.4, f"预期静态切分严重偏斜，实际 {st_static}"
    assert st_lpt["imbalance_ratio"] < 1.05, f"LPT 后应接近均衡，实际 {st_lpt}"
    assert st_red["imbalance_ratio"] < 1.05, f"LPT+冗余副本后应接近均衡，实际 {st_red}"

    # 场景 B: 单极热专家（K=1，70% token 全部命中 expert 0 -> 纯 LPT 无法拆分单专家，冗余副本可拆卡）
    gen = torch.Generator(device=device).manual_seed(702)
    n_hot = int(T * 0.7)
    hot_ids = torch.zeros((n_hot, 1), dtype=torch.int32, device=device)
    cold_ids = torch.randint(1, E_log, (T - n_hot, 1), generator=gen, dtype=torch.int32, device=device)
    ids_single_hot = torch.cat([hot_ids, cold_ids], dim=0)
    loads_hot = torch.bincount(ids_single_hot.reshape(-1).long(), minlength=E_log).float()

    plan_hot_lpt = rebalance_experts(loads_hot, ep_size=world_size, num_redundant=0, device=device)
    plan_hot_red = rebalance_experts(loads_hot, ep_size=world_size, num_redundant=8, device=device)

    st_hot_lpt = compute_rank_load_stats(remap_logical_to_physical(ids_single_hot, plan_hot_lpt), plan_hot_lpt)
    st_hot_red = compute_rank_load_stats(remap_logical_to_physical(ids_single_hot, plan_hot_red), plan_hot_red)

    assert st_hot_lpt["imbalance_ratio"] > 1.35, "单极热专家下纯 LPT 理论下界应 >= 1.4x"
    assert st_hot_red["imbalance_ratio"] < 1.10, f"冗余副本应显著拆解单极热专家，实际 {st_hot_red}"

    _rank0_print(
        "[PASS] test_02_skew_imbalance_reduction_lpt_vs_redundant\n"
        f"       Zipf (K=8): static={st_static['imbalance_ratio']:.3f}x {st_static['rank_loads']} -> "
        f"LPT={st_lpt['imbalance_ratio']:.3f}x {st_lpt['rank_loads']} -> "
        f"LPT+8rep={st_red['imbalance_ratio']:.3f}x {st_red['rank_loads']}\n"
        f"       Single-Hot: LPT-only={st_hot_lpt['imbalance_ratio']:.3f}x {st_hot_lpt['rank_loads']} -> "
        f"LPT+8rep={st_hot_red['imbalance_ratio']:.3f}x {st_hot_red['rank_loads']}"
    )

def test_03_remap_lossless_and_replica_balance(
    rank: int, world_size: int, device: torch.device
) -> None:
    E_log, K, T = 16, 4, 1024
    ids_log, _ = _make_zipf_routing(T, E_log, K, alpha=1.5, device=device, seed=703)
    loads = torch.bincount(ids_log.reshape(-1).long(), minlength=E_log).float()
    plan = rebalance_experts(loads, ep_size=world_size, num_redundant=4, device=device)

    ids_phy = remap_logical_to_physical(ids_log, plan, mode="round_robin")
    assert ids_phy.dtype == torch.int32 and ids_phy.shape == ids_log.shape
    assert (ids_phy >= 0).all() and (ids_phy < plan.num_physical_experts).all()
    # 严格逻辑无损：phy2log[ids_phy] 必须逐元素等于原逻辑专家 ID
    assert torch.equal(plan.phy2log[ids_phy.long()], ids_log.long())

    # 验证最热专家（多副本）的各物理副本流量大致均分
    hottest = int(torch.argmax(plan.logcnt).item())
    c = int(plan.logcnt[hottest].item())
    assert c >= 2
    rep_phys = plan.log2phy[hottest, :c]
    rep_counts = [(ids_phy == p).sum().item() for p in rep_phys]
    assert max(rep_counts) / max(1, min(rep_counts)) < 1.25, f"副本分流不均: {rep_counts}"

    _rank0_print(f"[PASS] test_03_remap_lossless_and_replica_balance (hottest e={hottest}, rep_counts={rep_counts})")

@torch.no_grad()
def test_04_olmoe_eplb_redundant_e2e_bitwise_parity(
    rank: int, world_size: int, device: torch.device
) -> None:
    """OLMoE 真实规格（E_log=64 -> E_phy=72, K=8, H=2048, I=1024, BF16）+ Zipf + EPLB 冗余副本全链路对齐。"""
    E_log, K, H, I, B = 64, 8, 2048, 1024, 16
    num_redundant = 8
    E_phy = E_log + num_redundant
    T_per_rank = [64 for _ in range(world_size)]
    T_total = sum(T_per_rank)
    sl = slice(rank * 64, (rank + 1) * 64)

    gen = torch.Generator(device=device).manual_seed(704)
    x_g = torch.randn((T_total, H), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    ids_log_g, w_g = _make_zipf_routing(T_total, E_log, K, alpha=1.2, device=device, seed=704)
    w13_log = torch.randn((E_log, H, 2 * I), generator=gen, device=device, dtype=torch.bfloat16) * (H ** -0.5)
    w2_log = torch.randn((E_log, I, H), generator=gen, device=device, dtype=torch.bfloat16) * (I ** -0.5)

    # 1. 原始 64 专家单卡 W8 参考
    y_ref = _single_gpu_w8_moe_infer(x_g, ids_log_g, w_g, w13_log, w2_log, block_size=B)[sl]

    # 2. 基于全局路由负载构建 EPLB 规划（64 逻辑 -> 72 物理，每卡 36 本地专家）
    loads = torch.bincount(ids_log_g.reshape(-1).long(), minlength=E_log).float()
    static_plan = _make_static_plan(E_log, world_size, device)
    eplb_plan = rebalance_experts(loads, ep_size=world_size, num_redundant=num_redundant, device=device)

    ids_phy_g = remap_logical_to_physical(ids_log_g, eplb_plan)
    st_before = compute_rank_load_stats(ids_log_g, static_plan)
    st_after = compute_rank_load_stats(ids_phy_g, eplb_plan)

    w13_phy, w2_phy = materialize_physical_weights(w13_log, w2_log, eplb_plan)
    layer = EPMoELayer(E_phy // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_phy, w2_phy, eplb_plan.expert_to_rank, eplb_plan.global_to_local_eid)
    del w13_phy, w2_phy  # 释放中间物理全量权重，省显存

    y_a = layer(x_g[sl], ids_phy_g[sl], w_g[sl], eplb_plan.expert_to_rank, eplb_plan.global_to_local_eid, comm_mode="slot")
    y_b = layer(x_g[sl], ids_phy_g[sl], w_g[sl], eplb_plan.expert_to_rank, eplb_plan.global_to_local_eid, comm_mode="dedup")
    y_c = layer(x_g[sl], ids_phy_g[sl], w_g[sl], eplb_plan.expert_to_rank, eplb_plan.global_to_local_eid, comm_mode="prereduce")

    assert torch.equal(y_a, y_ref), "EPLB+冗余副本下 Route A 与原始 64 专家单卡未逐比特一致"
    assert torch.equal(y_b, y_ref), "EPLB+冗余副本下 Route B 与原始 64 专家单卡未逐比特一致"
    c_max = (y_c.float() - y_ref.float()).abs().max().item()
    c_rel = ((y_c.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-9)).item()
    c_flip_pct = 100.0 * (y_c != y_ref).float().mean().item()
    assert c_rel < 2e-2 and c_max < 5e-2

    _rank0_print(
        "[PASS] test_04_olmoe_eplb_redundant_e2e_bitwise_parity\n"
        f"       Imbalance : static={st_before['imbalance_ratio']:.3f}x {st_before['rank_loads']} -> "
        f"EPLB+8rep={st_after['imbalance_ratio']:.3f}x {st_after['rank_loads']}\n"
        f"       Route A/B : vs 64-expert Single-GPU = 0.0 bitwise!\n"
        f"       Route C   : max_diff={c_max:.4e}, rel_l2={c_rel:.4e}, bit_flip={c_flip_pct:.2f}%"
    )

    del layer, x_g, ids_log_g, ids_phy_g, w_g, w13_log, w2_log, y_ref, y_a, y_b, y_c
    torch.cuda.empty_cache()


def test_05_eplb_redundant_training_gradient_merge(
    rank: int, world_size: int, device: torch.device
) -> None:
    """验证冗余副本训练时：把所有卡上同一逻辑专家的副本梯度归约回逻辑专家，与单卡梯度一致。"""
    E_log, K, H, I, B = 8, 2, 64, 32, 16
    num_redundant = 2
    E_phy = E_log + num_redundant
    T_per_rank = [16 for _ in range(world_size)]
    T_total = sum(T_per_rank)
    sl = slice(rank * 16, (rank + 1) * 16)

    gen = torch.Generator(device=device).manual_seed(705)
    x_g0 = torch.randn((T_total, H), generator=gen, device=device, dtype=torch.float32) * 0.5
    ids_log_g, w_g = _make_zipf_routing(T_total, E_log, K, alpha=1.4, device=device, seed=705)
    w13_log0 = torch.randn((E_log, H, 2 * I), generator=gen, device=device, dtype=torch.float32) * (H ** -0.5)
    w2_log0 = torch.randn((E_log, I, H), generator=gen, device=device, dtype=torch.float32) * (I ** -0.5)
    grad_out_g = torch.randn((T_total, H), generator=gen, device=device, dtype=torch.float32) * 0.5

    # 单卡原始 8 专家训练参考
    x_ref = x_g0.clone().detach().requires_grad_(True)
    w13_ref = w13_log0.clone().detach().requires_grad_(True)
    w2_ref = w2_log0.clone().detach().requires_grad_(True)
    y_ref = _single_gpu_w8_moe_train(x_ref, ids_log_g, w_g, w13_ref, w2_ref, block_size=B)
    y_ref.backward(grad_out_g)

    # 双卡 EPLB 10 物理专家（含 2 冗余副本）训练
    loads = torch.bincount(ids_log_g.reshape(-1).long(), minlength=E_log).float()
    plan = rebalance_experts(loads, ep_size=world_size, num_redundant=num_redundant, device=device)
    ids_phy_g = remap_logical_to_physical(ids_log_g, plan)
    w13_phy, w2_phy = materialize_physical_weights(w13_log0, w2_log0, plan)

    layer = EPMoELayer(E_phy // world_size, H, I, block_size=B, dtype=torch.float32, device=device)
    layer.load_from_global_weight(w13_phy, w2_phy, plan.expert_to_rank, plan.global_to_local_eid)
    x_local = x_g0[sl].clone().detach().requires_grad_(True)

    y_ep = layer(x_local, ids_phy_g[sl], w_g[sl], plan.expert_to_rank, plan.global_to_local_eid, comm_mode="dedup")
    y_ep.backward(grad_out_g[sl])

    torch.testing.assert_close(y_ep, y_ref[sl].detach(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_local.grad, x_ref.grad[sl], atol=1e-4, rtol=1e-4)

    # 把本卡各局部物理专家的梯度累加回全局逻辑专家槽位，再跨卡 all_reduce 合并多副本梯度
    dw13_log_merged = torch.zeros_like(w13_log0)
    dw2_log_merged = torch.zeros_like(w2_log0)
    my_phy_idx = torch.nonzero(plan.expert_to_rank == rank, as_tuple=False).reshape(-1)
    my_local_idx = plan.global_to_local_eid[my_phy_idx].long()
    my_log_idx = plan.phy2log[my_phy_idx].long()
    dw13_log_merged.index_add_(0, my_log_idx, layer.w13.grad[my_local_idx])
    dw2_log_merged.index_add_(0, my_log_idx, layer.w2.grad[my_local_idx])
    dist.all_reduce(dw13_log_merged, op=dist.ReduceOp.SUM)
    dist.all_reduce(dw2_log_merged, op=dist.ReduceOp.SUM)

    torch.testing.assert_close(dw13_log_merged, w13_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dw2_log_merged, w2_ref.grad, atol=1e-4, rtol=1e-4)

    _rank0_print("[PASS] test_05_eplb_redundant_training_gradient_merge")


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2, f"请至少使用 2 张 GPU 运行，当前 world_size={world_size}"
        _rank0_print(f"Running EPLB (Step 3) tests on world_size={world_size} ...")

        tests = [
            test_01_plan_structural_invariants,
            test_02_skew_imbalance_reduction_lpt_vs_redundant,
            test_03_remap_lossless_and_replica_balance,
            test_04_olmoe_eplb_redundant_e2e_bitwise_parity,
            test_05_eplb_redundant_training_gradient_merge,
        ]
        for fn in tests:
            dist.barrier()
            fn(rank, world_size, device)
            dist.barrier()

        _rank0_print("ALL 5 EPLB TESTS PASSED!")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()