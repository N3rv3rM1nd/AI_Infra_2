"""
双卡 EP=2 三路通信（Route A slot / Route B dedup / Route C prereduce）
正确性、压缩比、EPLB 迁移漂移与自动求导测试（Step 2B）

运行方式（先用 nvidia-smi 确认两张空闲卡，默认 1,2）：
    CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 tests/test_ep_comm_dedup.py
"""

from datetime import timedelta
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

from adapters.ep_moe_layer import EPMoELayer
from distributed.ep_comm_dedup import build_ep_dedup_meta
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

def _make_static_mapping(num_experts: int, ep_size: int, device: torch.device):
    assert num_experts % ep_size == 0
    per_rank = num_experts // ep_size
    eids = torch.arange(num_experts, device=device, dtype=torch.int64)
    expert_to_rank = eids // per_rank
    global_to_local_eid = (eids % per_rank).to(torch.int32)
    return expert_to_rank, global_to_local_eid

def _make_interleaved_eplb_mapping(num_experts: int, ep_size: int, device: torch.device):
    eids = torch.arange(num_experts, device=device, dtype=torch.int64)
    expert_to_rank = eids % ep_size
    global_to_local_eid = torch.empty(num_experts, device=device, dtype=torch.int32)
    for r in range(ep_size):
        idx = torch.nonzero(expert_to_rank == r, as_tuple=False).squeeze(-1)
        global_to_local_eid[idx] = torch.arange(
            idx.numel() - 1, -1, -1, device=device, dtype=torch.int32
        )
    return expert_to_rank, global_to_local_eid

@torch.no_grad()
def single_gpu_w8_moe_infer(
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

def single_gpu_w8_moe_train(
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

def _make_shared_problem(
    T_per_rank: list[int],
    E: int,
    K: int,
    H: int,
    I: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
    force_expert_upper: int | None = None,
):
    T_total = sum(T_per_rank)
    gen = torch.Generator(device=device).manual_seed(seed)
    x_global = torch.randn((T_total, H), generator=gen, device=device, dtype=dtype) * 0.5
    upper = E if force_expert_upper is None else force_expert_upper
    logits = torch.randn((T_total, upper), generator=gen, device=device, dtype=torch.float32)
    probs = F.softmax(logits, dim=-1)
    topk_weights_global, topk_ids_global = torch.topk(probs, K, dim=-1)
    topk_weights_global = topk_weights_global / topk_weights_global.sum(dim=-1, keepdim=True)
    topk_ids_global = topk_ids_global.to(torch.int32)

    w13_global = torch.randn((E, H, 2 * I), generator=gen, device=device, dtype=dtype) * (H ** -0.5)
    w2_global = torch.randn((E, I, H), generator=gen, device=device, dtype=dtype) * (I ** -0.5)
    grad_out_global = torch.randn((T_total, H), generator=gen, device=device, dtype=dtype) * 0.5
    return x_global, topk_ids_global, topk_weights_global, w13_global, w2_global, grad_out_global

def _rank_slice(T_per_rank: list[int], rank: int) -> slice:
    start = sum(T_per_rank[:rank])
    return slice(start, start + T_per_rank[rank])

@torch.no_grad()
def test_01_route_b_bitwise_parity_and_4x_compression(
    rank: int, world_size: int, device: torch.device
) -> None:
    """K=8, EP=2 下验证 Route B 的 ~4x Dispatch 压缩率与严格 0.0 逐比特一致性。"""
    E, K, H, I, B = 64, 8, 256, 128, 16
    T_per_rank = [64 + 16 * r for r in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_static_mapping(E, world_size, device)

    x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.bfloat16, device, seed=601
    )
    y_ref = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]

    # 检查元数据去重压缩率
    T_local = T_per_rank[rank]
    meta = build_ep_dedup_meta(ids_g[sl], e2r, g2l, topk_weights=None)
    u_send = meta.send_tok_ids.numel()
    ratio = u_send / (T_local * K)
    assert u_send <= T_local * world_size, f"去重后 token 数 {u_send} 不应超过 T*EP={T_local * world_size}"
    assert ratio <= 0.27, f"K=8, EP=2 下预期 Dispatch 压缩比 <= 0.27，实际为 {ratio:.3f}"

    layer = EPMoELayer(E // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_g, w2_g, e2r, g2l)

    y_slot = layer(x_g[sl], ids_g[sl], w_g[sl], e2r, g2l, comm_mode="slot")
    y_dedup = layer(x_g[sl], ids_g[sl], w_g[sl], e2r, g2l, comm_mode="dedup")

    assert torch.equal(y_slot, y_ref), "Route A 与单卡非逐比特一致"
    assert torch.equal(y_dedup, y_ref), (
        f"[rank {rank}] Route B 与单卡非逐比特一致，max_diff={(y_dedup.float() - y_ref.float()).abs().max().item()}"
    )
    assert torch.equal(y_dedup, y_slot), "Route B 与 Route A 非逐比特一致"

    _rank0_print(
        f"[PASS] test_01_route_b_bitwise_parity_and_4x_compression "
        f"(dispatch_ratio={ratio:.3f}, -{100 * (1 - ratio):.1f}% bytes, 0.0 bitwise!)"
    )


@torch.no_grad()
def test_02_olmoe_three_routes_and_eplb_drift_tradeoff(
    rank: int, world_size: int, device: torch.device
) -> None:
    """OLMoE 真实规格（E=64, K=8, H=2048, I=1024, BF16）三路对比 + EPLB 迁移漂移量化。"""
    E, K, H, I, B = 64, 8, 2048, 1024, 16
    T_per_rank = [32 for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)

    x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.bfloat16, device, seed=602
    )
    y_ref = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]

    # 1. 静态切分下跑三路
    e2r_s, g2l_s = _make_static_mapping(E, world_size, device)
    layer = EPMoELayer(E // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_g, w2_g, e2r_s, g2l_s)

    y_a_s = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_s, g2l_s, comm_mode="slot")
    y_b_s = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_s, g2l_s, comm_mode="dedup")
    y_c_s = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_s, g2l_s, comm_mode="prereduce")

    # 2. 切换到非连续交错 + 局部反序 EPLB 映射后重跑三路
    e2r_e, g2l_e = _make_interleaved_eplb_mapping(E, world_size, device)
    layer.load_from_global_weight(w13_g, w2_g, e2r_e, g2l_e)

    y_a_e = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_e, g2l_e, comm_mode="slot")
    y_b_e = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_e, g2l_e, comm_mode="dedup")
    y_c_e = layer(x_g[sl], ids_g[sl], w_g[sl], e2r_e, g2l_e, comm_mode="prereduce")

    # Route A & Route B 必须严格 0.0 逐比特一致且跨 EPLB 迁移零漂移
    assert torch.equal(y_a_s, y_ref) and torch.equal(y_a_e, y_ref)
    assert torch.equal(y_b_s, y_ref) and torch.equal(y_b_e, y_ref)

    # Route C 允许微小浮点误差，但数值必须高度接近，并量化其漂移
    c_vs_ref_max = (y_c_s.float() - y_ref.float()).abs().max().item()
    c_vs_ref_rel = (
        (y_c_s.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-9)
    ).item()
    c_mig_max = (y_c_e.float() - y_c_s.float()).abs().max().item()
    c_mig_mismatch_pct = 100.0 * (y_c_e != y_c_s).float().mean().item()

    assert c_vs_ref_rel < 2e-2 and c_vs_ref_max < 5e-2, (
        f"[rank {rank}] Route C 数值误差过大: max={c_vs_ref_max:.4e}, rel_l2={c_vs_ref_rel:.4e}"
    )

    _rank0_print(
        f"[PASS] test_02_olmoe_three_routes_and_eplb_drift_tradeoff\n"
        f"       Route A (slot)     : vs_single=0.0, eplb_mig_drift=0.0\n"
        f"       Route B (dedup)    : vs_single=0.0, eplb_mig_drift=0.0 (Dispatch -75%)\n"
        f"       Route C (prereduce): vs_single_max={c_vs_ref_max:.4e} (rel_l2={c_vs_ref_rel:.4e}), "
        f"eplb_mig_max={c_mig_max:.4e}, bit_mismatch={c_mig_mismatch_pct:.2f}% (Both -75%)"
    )

    del layer, x_g, ids_g, w_g, w13_g, w2_g, y_ref, y_a_s, y_b_s, y_c_s, y_a_e, y_b_e, y_c_e
    torch.cuda.empty_cache()


@torch.no_grad()
def test_03_single_rank_only_and_mixed_tokens_edge_case(
    rank: int, world_size: int, device: torch.device
) -> None:
    """构造仅命中 Rank 0、仅命中 Rank 1、以及跨双卡的混合 token（U_send < T * EP）。"""
    E, K, H, I, B = 16, 4, 128, 64, 16
    per_rank = E // world_size
    T = 24
    T_per_rank = [T for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_static_mapping(E, world_size, device)

    x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.bfloat16, device, seed=603
    )
    # 覆写部分 token 的路由：前 1/3 全落 Rank 0，中 1/3 全落 Rank 1，后 1/3 跨双卡
    for r in range(world_size):
        base = r * T
        ids_g[base : base + 8] = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)
        ids_g[base + 8 : base + 16] = torch.tensor(
            [per_rank, per_rank + 1, per_rank + 2, per_rank + 3], device=device, dtype=torch.int32
        )
        ids_g[base + 16 : base + 24] = torch.tensor(
            [0, 1, per_rank, per_rank + 1], device=device, dtype=torch.int32
        )

    meta = build_ep_dedup_meta(ids_g[sl], e2r, g2l, topk_weights=w_g[sl])
    # 8 个只去 Rank0 + 8 个只去 Rank1 + 8 个去双卡 -> U_send 必须恰好等于 8 + 8 + 16 = 32
    assert meta.send_tok_ids.numel() == 32, f"期望 U_send=32，实际 {meta.send_tok_ids.numel()}"
    assert meta.tok_send_splits == [16, 16], f"期望 tok_send_splits=[16, 16]，实际 {meta.tok_send_splits}"

    y_ref = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]
    layer = EPMoELayer(per_rank, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_g, w2_g, e2r, g2l)

    y_dedup = layer(x_g[sl], ids_g[sl], w_g[sl], e2r, g2l, comm_mode="dedup")
    y_pre = layer(x_g[sl], ids_g[sl], w_g[sl], e2r, g2l, comm_mode="prereduce")

    assert torch.equal(y_dedup, y_ref), "混合单/双卡路由下 Route B 未逐比特一致"
    torch.testing.assert_close(y_pre, y_ref, atol=3e-2, rtol=3e-2)

    _rank0_print("[PASS] test_03_single_rank_only_and_mixed_tokens_edge_case")


def test_04_extreme_skew_empty_rank_dedup_and_prereduce(
    rank: int, world_size: int, device: torch.device
) -> None:
    """100% 路由仅落 Rank 0（Rank 1 total_slot_recv == total_tok_recv == 0），验证推+训零死锁。"""
    E, K, H, I, B = 8, 2, 64, 32, 16
    per_rank = E // world_size
    T_per_rank = [10 for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_static_mapping(E, world_size, device)

    x_g0, ids_g, w_g, w13_g0, w2_g0, grad_out_g = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.float32, device, seed=604, force_expert_upper=per_rank
    )

    with torch.no_grad():
        y_ref_inf = single_gpu_w8_moe_infer(x_g0, ids_g, w_g, w13_g0, w2_g0, block_size=B)[sl]

    x_ref = x_g0.clone().detach().requires_grad_(True)
    w13_ref = w13_g0.clone().detach().requires_grad_(True)
    w2_ref = w2_g0.clone().detach().requires_grad_(True)
    y_ref_tr = single_gpu_w8_moe_train(x_ref, ids_g, w_g, w13_ref, w2_ref, block_size=B)
    y_ref_tr.backward(grad_out_g)

    for mode in ("dedup", "prereduce"):
        layer = EPMoELayer(per_rank, H, I, block_size=B, dtype=torch.float32, device=device)
        layer.load_from_global_weight(w13_g0, w2_g0, e2r, g2l)

        # 推理
        with torch.no_grad():
            y_inf = layer(x_g0[sl], ids_g[sl], w_g[sl], e2r, g2l, comm_mode=mode)
            if mode == "dedup":
                assert torch.equal(y_inf, y_ref_inf)
            else:
                torch.testing.assert_close(y_inf, y_ref_inf, atol=1e-5, rtol=1e-5)

        # 训练反向
        x_local = x_g0[sl].clone().detach().requires_grad_(True)
        y_tr = layer(x_local, ids_g[sl], w_g[sl], e2r, g2l, comm_mode=mode)
        y_tr.backward(grad_out_g[sl])

        torch.testing.assert_close(y_tr, y_ref_tr[sl].detach(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_local.grad, x_ref.grad[sl], atol=1e-4, rtol=1e-4)
        assert layer.w13.grad is not None and layer.w2.grad is not None
        if rank == 0:
            torch.testing.assert_close(layer.w13.grad, w13_ref.grad[:per_rank], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(layer.w2.grad, w2_ref.grad[:per_rank], atol=1e-4, rtol=1e-4)
        else:
            assert torch.equal(layer.w13.grad, torch.zeros_like(layer.w13))
            assert torch.equal(layer.w2.grad, torch.zeros_like(layer.w2))

    _rank0_print("[PASS] test_04_extreme_skew_empty_rank_dedup_and_prereduce")


def test_05_train_autograd_dx_dw_parity_dedup_and_prereduce(
    rank: int, world_size: int, device: torch.device
) -> None:
    """不对称 T + 非连续 EPLB 映射下，验证 Route B & Route C 的 FP32/BF16 前反向梯度。"""
    E, K, H, I, B = 8, 4, 64, 32, 16
    T_per_rank = [11 + 6 * r for r in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_interleaved_eplb_mapping(E, world_size, device)
    my_global_idx = torch.nonzero(e2r == rank, as_tuple=False).reshape(-1)
    my_local_eid = g2l[my_global_idx].long()

    for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 5e-2, 5e-2)):
        x_g0, ids_g, w_g, w13_g0, w2_g0, grad_out_g = _make_shared_problem(
            T_per_rank, E, K, H, I, dtype, device, seed=605
        )
        x_ref = x_g0.clone().detach().requires_grad_(True)
        w13_ref = w13_g0.clone().detach().requires_grad_(True)
        w2_ref = w2_g0.clone().detach().requires_grad_(True)
        y_ref = single_gpu_w8_moe_train(x_ref, ids_g, w_g, w13_ref, w2_ref, block_size=B)
        y_ref.backward(grad_out_g)

        exp_dw13 = torch.empty((E // world_size, H, 2 * I), dtype=dtype, device=device)
        exp_dw2 = torch.empty((E // world_size, I, H), dtype=dtype, device=device)
        exp_dw13.index_copy_(0, my_local_eid, w13_ref.grad[my_global_idx])
        exp_dw2.index_copy_(0, my_local_eid, w2_ref.grad[my_global_idx])

        for mode in ("dedup", "prereduce"):
            layer = EPMoELayer(E // world_size, H, I, block_size=B, dtype=dtype, device=device)
            layer.load_from_global_weight(w13_g0, w2_g0, e2r, g2l)
            x_local = x_g0[sl].clone().detach().requires_grad_(True)

            y_ep = layer(x_local, ids_g[sl], w_g[sl], e2r, g2l, comm_mode=mode)
            y_ep.backward(grad_out_g[sl])

            torch.testing.assert_close(y_ep, y_ref[sl].detach(), atol=atol, rtol=rtol)
            torch.testing.assert_close(x_local.grad, x_ref.grad[sl], atol=atol, rtol=rtol)
            torch.testing.assert_close(layer.w13.grad, exp_dw13, atol=atol, rtol=rtol)
            torch.testing.assert_close(layer.w2.grad, exp_dw2, atol=atol, rtol=rtol)

    _rank0_print("[PASS] test_05_train_autograd_dx_dw_parity_dedup_and_prereduce")


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2, f"请至少使用 2 张 GPU 运行，当前 world_size={world_size}"
        _rank0_print(f"Running EP Dedup & Pre-Reduce (Step 2B) tests on world_size={world_size} ...")

        tests = [
            test_01_route_b_bitwise_parity_and_4x_compression,
            test_02_olmoe_three_routes_and_eplb_drift_tradeoff,
            test_03_single_rank_only_and_mixed_tokens_edge_case,
            test_04_extreme_skew_empty_rank_dedup_and_prereduce,
            test_05_train_autograd_dx_dw_parity_dedup_and_prereduce,
        ]
        for fn in tests:
            dist.barrier()
            fn(rank, world_size, device)
            dist.barrier()

        _rank0_print("ALL 5 STEP 2B DEDUP / PREREDUCE TESTS PASSED!")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()