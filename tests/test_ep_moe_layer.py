"""
双卡 EP=2 MoE 层（Route A）推理逐比特对齐 + 训练梯度核对测试（Step 2A）

运行方式（先用 nvidia-smi 确认两张空闲卡，默认 1,2）：
    CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 tests/test_ep_moe_layer.py
"""

from datetime import timedelta
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

from adapters.ep_moe_layer import EPMoELayer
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
    """非连续交错映射 + 每卡局部编号反序（模拟 EPLB 迁移后的任意拓扑）。"""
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
    """与 EPMoELayer 推理路径完全同源的单卡 W8 Triton MoE 参考。"""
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
        h,
        w2_global,
        layout.block_to_expert,
        layout.tk_pad,
        block_size,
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
    """与 EPMoELayer 训练路径完全同源的单卡可导 Triton MoE 参考。"""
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
    """在每张卡上用相同 seed 构造完全一致的全局输入与权重，再按 rank 切片。"""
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
    end = start + T_per_rank[rank]
    return slice(start, end)


@torch.no_grad()
def test_01_infer_bitwise_parity_static_bf16_and_fp32(
    rank: int, world_size: int, device: torch.device
) -> None:
    E, K, H, I, B = 16, 4, 128, 64, 16
    T_per_rank = [15 + 8 * r for r in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    expert_to_rank, global_to_local_eid = _make_static_mapping(E, world_size, device)

    for dtype in (torch.bfloat16, torch.float32):
        x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
            T_per_rank, E, K, H, I, dtype, device, seed=101
        )
        y_ref_g = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)
        y_ref_local = y_ref_g[sl]

        layer = EPMoELayer(
            num_local_experts=E // world_size,
            hidden_size=H,
            intermediate_size=I,
            block_size=B,
            dtype=dtype,
            device=device,
        )
        layer.load_from_global_weight(w13_g, w2_g, expert_to_rank, global_to_local_eid)

        y_ep = layer(x_g[sl], ids_g[sl], w_g[sl], expert_to_rank, global_to_local_eid)
        max_diff = (y_ep.float() - y_ref_local.float()).abs().max().item()

        diff = (y_ep - y_ref_local).abs().max(dim=-1).values  # [T_local]
        
        bad_tokens = torch.nonzero(diff > 0, as_tuple=False).reshape(-1)
        print(f"[rank {rank}] bad_tokens count: {bad_tokens.numel()}/{diff.numel()}")
        if bad_tokens.numel() > 0:
            t0 = bad_tokens[0].item()
            eids = eids = ids_g[sl][t0]
            print(f"[rank {rank}] sample bad token {t0}: topk_ids={eids.tolist()}, "
                f"ranks={expert_to_rank[eids].tolist()}, diff={diff[t0].item():.4f}")

        
        assert torch.equal(y_ep, y_ref_local), (
            f"[rank {rank}][{dtype}] 推理结果与单卡非逐比特一致，max_abs_diff={max_diff:.6e}"
        )

    _rank0_print("[PASS] test_01_infer_bitwise_parity_static_bf16_and_fp32 (0.0 bitwise!)")


@torch.no_grad()
def test_02_infer_eplb_migration_bitwise_invariance(
    rank: int, world_size: int, device: torch.device
) -> None:
    """验证单卡 vs 静态 EP=2 vs 非连续 EPLB 迁移 EP=2 三路输出 0.0 逐比特一致。"""
    E, K, H, I, B = 16, 4, 128, 64, 16
    T_per_rank = [20 for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)

    x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.bfloat16, device, seed=202
    )
    y_ref_local = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]

    # 1. 静态映射
    e2r_s, g2l_s = _make_static_mapping(E, world_size, device)
    layer_s = EPMoELayer(E // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer_s.load_from_global_weight(w13_g, w2_g, e2r_s, g2l_s)
    y_static = layer_s(x_g[sl], ids_g[sl], w_g[sl], e2r_s, g2l_s)

    # 2. 非连续交错 + 局部反序 EPLB 映射
    e2r_e, g2l_e = _make_interleaved_eplb_mapping(E, world_size, device)
    layer_e = EPMoELayer(E // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer_e.load_from_global_weight(w13_g, w2_g, e2r_e, g2l_e)
    y_eplb = layer_e(x_g[sl], ids_g[sl], w_g[sl], e2r_e, g2l_e)

    assert torch.equal(y_static, y_ref_local), (
        f"[rank {rank}] static vs single-GPU diff={(y_static.float() - y_ref_local.float()).abs().max().item()}"
    )
    assert torch.equal(y_eplb, y_ref_local), (
        f"[rank {rank}] EPLB vs single-GPU diff={(y_eplb.float() - y_ref_local.float()).abs().max().item()}"
    )
    assert torch.equal(y_eplb, y_static), "EPLB 迁移前后结果发生漂移"

    _rank0_print("[PASS] test_02_infer_eplb_migration_bitwise_invariance (0.0 bitwise!)")


def test_03_train_autograd_dx_dw_parity_fp32_and_bf16(
    rank: int, world_size: int, device: torch.device
) -> None:
    E, K, H, I, B = 8, 2, 64, 32, 16
    T_per_rank = [11 + 6 * r for r in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    # 故意用非连续 EPLB 映射同时检验梯度映射
    e2r, g2l = _make_interleaved_eplb_mapping(E, world_size, device)
    my_global_idx = torch.nonzero(e2r == rank, as_tuple=False).reshape(-1)
    my_local_eid = g2l[my_global_idx].long()

    for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 5e-2, 5e-2)):
        x_g0, ids_g, w_g, w13_g0, w2_g0, grad_out_g = _make_shared_problem(
            T_per_rank, E, K, H, I, dtype, device, seed=303
        )

        # 单卡全局训练参考
        x_ref = x_g0.clone().detach().requires_grad_(True)
        w13_ref = w13_g0.clone().detach().requires_grad_(True)
        w2_ref = w2_g0.clone().detach().requires_grad_(True)
        y_ref = single_gpu_w8_moe_train(x_ref, ids_g, w_g, w13_ref, w2_ref, block_size=B)
        y_ref.backward(grad_out_g)

        # 双卡 EP=2 训练
        layer = EPMoELayer(E // world_size, H, I, block_size=B, dtype=dtype, device=device)
        layer.load_from_global_weight(w13_g0, w2_g0, e2r, g2l)
        x_local = x_g0[sl].clone().detach().requires_grad_(True)
        y_ep = layer(x_local, ids_g[sl], w_g[sl], e2r, g2l)
        y_ep.backward(grad_out_g[sl])

        # 1. 前向对比
        torch.testing.assert_close(y_ep, y_ref[sl].detach(), atol=atol, rtol=rtol)
        # 2. dX 对比
        assert x_local.grad is not None
        torch.testing.assert_close(x_local.grad, x_ref.grad[sl], atol=atol, rtol=rtol)
        # 3. dW13 / dW2 对比（按非连续映射对齐本卡每个局部专家）
        assert layer.w13.grad is not None and layer.w2.grad is not None
        exp_dw13 = torch.empty_like(layer.w13.grad)
        exp_dw2 = torch.empty_like(layer.w2.grad)
        exp_dw13.index_copy_(0, my_local_eid, w13_ref.grad[my_global_idx])
        exp_dw2.index_copy_(0, my_local_eid, w2_ref.grad[my_global_idx])

        torch.testing.assert_close(layer.w13.grad, exp_dw13, atol=atol, rtol=rtol)
        torch.testing.assert_close(layer.w2.grad, exp_dw2, atol=atol, rtol=rtol)

    _rank0_print("[PASS] test_03_train_autograd_dx_dw_parity_fp32_and_bf16")


def test_04_extreme_skew_empty_rank_infer_and_train(
    rank: int, world_size: int, device: torch.device
) -> None:
    """100% 路由全落 Rank 0（Rank 1 total_recv == 0），验证推+训零死锁与梯度精确。"""
    E, K, H, I, B = 8, 2, 64, 32, 16
    per_rank = E // world_size
    T_per_rank = [10 for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_static_mapping(E, world_size, device)

    x_g0, ids_g, w_g, w13_g0, w2_g0, grad_out_g = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.float32, device, seed=404, force_expert_upper=per_rank
    )

    layer = EPMoELayer(per_rank, H, I, block_size=B, dtype=torch.float32, device=device)
    layer.load_from_global_weight(w13_g0, w2_g0, e2r, g2l)

    # 1. 推理路径
    with torch.no_grad():
        y_ref_inf = single_gpu_w8_moe_infer(x_g0, ids_g, w_g, w13_g0, w2_g0, block_size=B)[sl]
        y_ep_inf = layer(x_g0[sl], ids_g[sl], w_g[sl], e2r, g2l)
        assert torch.equal(y_ep_inf, y_ref_inf), (
            f"[rank {rank}] 极端倾斜推理不一致，diff={(y_ep_inf - y_ref_inf).abs().max().item()}"
        )

    # 2. 训练路径
    x_ref = x_g0.clone().detach().requires_grad_(True)
    w13_ref = w13_g0.clone().detach().requires_grad_(True)
    w2_ref = w2_g0.clone().detach().requires_grad_(True)
    y_ref_tr = single_gpu_w8_moe_train(x_ref, ids_g, w_g, w13_ref, w2_ref, block_size=B)
    y_ref_tr.backward(grad_out_g)

    x_local = x_g0[sl].clone().detach().requires_grad_(True)
    y_ep_tr = layer(x_local, ids_g[sl], w_g[sl], e2r, g2l)
    y_ep_tr.backward(grad_out_g[sl])

    torch.testing.assert_close(y_ep_tr, y_ref_tr[sl].detach(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_local.grad, x_ref.grad[sl], atol=1e-4, rtol=1e-4)
    assert layer.w13.grad is not None and layer.w2.grad is not None
    if rank == 0:
        torch.testing.assert_close(layer.w13.grad, w13_ref.grad[:per_rank], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(layer.w2.grad, w2_ref.grad[:per_rank], atol=1e-4, rtol=1e-4)
    else:
        assert torch.equal(layer.w13.grad, torch.zeros_like(layer.w13))
        assert torch.equal(layer.w2.grad, torch.zeros_like(layer.w2))

    _rank0_print("[PASS] test_04_extreme_skew_empty_rank_infer_and_train")


@torch.no_grad()
def test_05_olmoe_real_dims_infer_bitwise_parity(
    rank: int, world_size: int, device: torch.device
) -> None:
    """OLMoE 真实规格（E=64, K=8, H=2048, I=1024, BF16）推理逐比特 0.0 对齐。"""
    E, K, H, I, B = 64, 8, 2048, 1024, 16
    T_per_rank = [32 for _ in range(world_size)]
    sl = _rank_slice(T_per_rank, rank)
    e2r, g2l = _make_static_mapping(E, world_size, device)

    x_g, ids_g, w_g, w13_g, w2_g, _ = _make_shared_problem(
        T_per_rank, E, K, H, I, torch.bfloat16, device, seed=505
    )
    y_ref_local = single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]

    layer = EPMoELayer(E // world_size, H, I, block_size=B, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_g, w2_g, e2r, g2l)
    y_ep = layer(x_g[sl], ids_g[sl], w_g[sl], e2r, g2l)

    max_diff = (y_ep.float() - y_ref_local.float()).abs().max().item()
    assert torch.equal(y_ep, y_ref_local), (
        f"[rank {rank}] OLMoE 真实规格非逐比特一致，max_abs_diff={max_diff:.6e}"
    )

    del layer, x_g, ids_g, w_g, w13_g, w2_g, y_ref_local, y_ep
    torch.cuda.empty_cache()
    _rank0_print("[PASS] test_05_olmoe_real_dims_infer_bitwise_parity (0.0 bitwise!)")


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2, f"请至少使用 2 张 GPU 运行，当前 world_size={world_size}"
        _rank0_print(f"Running EP MoE Layer (Step 2A) tests on world_size={world_size} ...")

        tests = [
            test_01_infer_bitwise_parity_static_bf16_and_fp32,
            test_02_infer_eplb_migration_bitwise_invariance,
            test_03_train_autograd_dx_dw_parity_fp32_and_bf16,
            test_04_extreme_skew_empty_rank_infer_and_train,
            test_05_olmoe_real_dims_infer_bitwise_parity,
        ]
        for fn in tests:
            dist.barrier()
            fn(rank, world_size, device)
            dist.barrier()

        _rank0_print("ALL 5 EP MOE LAYER TESTS PASSED!")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()