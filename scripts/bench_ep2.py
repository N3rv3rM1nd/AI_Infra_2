"""
W9 双卡 EP=2 MoE 三路通信权衡 + EPLB 动态负载均衡基准测试脚本

测试内容（OLMoE 真实规格 E=64, K=8, H=2048, I=1024, BF16）：
  Exp 0: 硬件/拓扑信息 + 独立 NCCL all_to_all_single 带宽与延迟基线
  Exp 1: 均匀路由下三路通信权衡（Single-GPU vs Route A slot vs Route B dedup vs Route C prereduce）
         含总延迟、四阶段拆解（meta/dispatch/compute/combine）、通信字节与压缩比、数值/比特漂移
  Exp 2: 偏斜路由下 EPLB 负载均衡（Static vs LPT-only vs LPT+8 Redundant）
         含 2A (OLMoE K=8 Zipf alpha=1.2) 与 2B (K=2 单极热专家，展示冗余副本突破 LPT 下界)
  Exp 3: 训练前向+反向（Route A slot vs Route B dedup）端到端耗时对比

运行示例：
  # 1. 实验室机器快速干跑验脚本（<30 秒，低显存）：
  CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 \
      scripts/bench_ep2.py --quick --out /tmp/bench_ep2_dryrun.json

  # 2. 干净 2x4090 完整正式基准（约 3~5 分钟）：
  CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 \
      scripts/bench_ep2.py --out docs/evidence/w9_ep2/bench_ep2_4090.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
import statistics
import subprocess
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton

from adapters.ep_moe_layer import EPMoELayer
from distributed.ep_comm import (
    build_ep_dispatch_meta,
    ep_combine,
    ep_dispatch,
)
from distributed.ep_comm_dedup import (
    build_ep_dedup_meta,
    ep_combine_prereduce,
    ep_combine_slot_from_dedup,
    ep_dispatch_dedup,
)
from distributed.eplb import (
    EPLBPlan,
    compute_rank_load_stats,
    materialize_physical_weights,
    rebalance_experts,
    remap_logical_to_physical,
)
from ops.triton.combine import combine_contiguous
from ops.triton.grouped_gemm import grouped_gemm_fwd, grouped_gemm_swiglu_fwd
from ops.triton.pipeline import build_gpu_layout_fast

# 兼容 PyTorch 2.13+ (all_gather_single/reduce_scatter_single) 与旧版 2.x (all_gather_into_tensor/reduce_scatter_tensor)
_all_gather_single = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_reduce_scatter_single = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)


def _r0_print(msg: str) -> None:
    if dist.get_rank() == 0:
        print(msg, flush=True)


def _get_topo_text() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"], stderr=subprocess.STDOUT, timeout=10
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception as e:
        return f"<unavailable: {e}>"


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


def _make_uniform_routing(T: int, E: int, K: int, device: torch.device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((T, E), generator=gen, device=device, dtype=torch.float32)
    probs = F.softmax(logits, dim=-1)
    weights, ids = torch.topk(probs, K, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids.to(torch.int32), weights


def _make_zipf_routing(
    T: int, E: int, K: int, alpha: float, device: torch.device, seed: int
):
    gen = torch.Generator(device=device).manual_seed(seed)
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    base_probs = ranks.pow(-alpha)
    base_probs = base_probs / base_probs.sum()
    u = torch.rand((T, E), generator=gen, device=device).clamp(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = torch.log(base_probs).unsqueeze(0) + gumbel
    top_vals, ids = torch.topk(scores, K, dim=-1)
    weights = F.softmax(top_vals, dim=-1)
    return ids.to(torch.int32), weights


def _make_single_hot_k2_routing(
    T: int, E: int, hot_prob: float, device: torch.device, seed: int
):
    """K=2 极端单热专家路由：hot_prob 比例的 token 必选 expert 0 作为 top-1，其余均匀随机。"""
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = torch.empty((T, 2), dtype=torch.int32, device=device)
    n_hot = int(T * hot_prob)
    ids[:n_hot, 0] = 0
    ids[:n_hot, 1] = torch.randint(1, E, (n_hot,), generator=gen, device=device, dtype=torch.int32)
    # 非热 token 选两个互异专家
    c0 = torch.randint(0, E, (T - n_hot,), generator=gen, device=device, dtype=torch.int32)
    c1 = (c0 + torch.randint(1, E, (T - n_hot,), generator=gen, device=device, dtype=torch.int32)) % E
    ids[n_hot:, 0] = c0
    ids[n_hot:, 1] = c1
    # 打乱顺序避免前热后冷的局部性偏差
    perm = torch.randperm(T, generator=gen, device=device)
    ids = ids[perm]
    w_raw = torch.rand((T, 2), generator=gen, device=device, dtype=torch.float32) + 0.2
    weights = w_raw / w_raw.sum(dim=-1, keepdim=True)
    return ids, weights


@torch.no_grad()
def _single_gpu_w8_moe_infer(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    T, K = topk_ids.shape
    E = w13.shape[0]
    layout = build_gpu_layout_fast(topk_ids, B=block_size, E=E)
    h = grouped_gemm_swiglu_fwd(
        x,
        w13,
        layout.block_to_expert,
        layout.tk_pad,
        block_size,
        perm=layout.perm,
        top_k=K,
    )
    z_pad = grouped_gemm_fwd(h, w2, layout.block_to_expert, layout.tk_pad, block_size)
    z_slots = z_pad.index_select(0, layout.pos.reshape(-1).long()).view(T, K, -1)
    return combine_contiguous(z_slots, topk_weights)


def _summarize_ms(samples: list[float]) -> dict:
    s = sorted(samples)
    p90_idx = min(len(s) - 1, int(0.9 * len(s)))
    return {
        "median_ms": round(float(statistics.median(s)), 4),
        "p90_ms": round(float(s[p90_idx]), 4),
        "mean_ms": round(float(statistics.mean(s)), 4),
        "min_ms": round(float(s[0]), 4),
    }


def _bench_distributed_fn(fn, warmup: int, iters: int, device: torch.device) -> dict:
    """跨卡同步计时：每次迭代 barrier 对齐起点，取 max(rank0, rank1) 墙钟 CUDA Event 时间。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    wall_samples: list[float] = []
    local_samples: list[float] = []
    t_buf = torch.empty((1,), dtype=torch.float32, device=device)

    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize(device)
        start_ev.record()
        fn()
        end_ev.record()
        end_ev.synchronize()
        ms = float(start_ev.elapsed_time(end_ev))
        local_samples.append(ms)
        t_buf[0] = ms
        dist.all_reduce(t_buf, op=dist.ReduceOp.MAX)
        wall_samples.append(float(t_buf[0].item()))

    res = _summarize_ms(wall_samples)
    res["local_median_ms"] = round(float(statistics.median(local_samples)), 4)
    return res


def _bench_single_gpu_fn(fn, warmup: int, iters: int, device: torch.device) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        start_ev.record()
        fn()
        end_ev.record()
        end_ev.synchronize()
        samples.append(float(start_ev.elapsed_time(end_ev)))
    return _summarize_ms(samples)


@torch.no_grad()
def _bench_stage_breakdown(
    layer: EPMoELayer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_to_rank: torch.Tensor,
    global_to_local_eid: torch.Tensor,
    comm_mode: str,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict:
    """拆解 meta / dispatch / compute / combine 四阶段耗时（记录各卡 compute 与全系统墙钟）。"""
    T, H = x.shape
    K = topk_ids.shape[1]
    elem_bytes = x.element_size()

    def _run_once(record_events: bool):
        if record_events:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)
            e4 = torch.cuda.Event(enable_timing=True)
            e0.record()
        if comm_mode == "slot":
            meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid, layer.ep_group)
            if record_events:
                e1.record()
            x_slots = x.unsqueeze(1).expand(T, K, H).reshape(T * K, H)
            x_recv = ep_dispatch(x_slots, meta, layer.ep_group)
            if record_events:
                e2.record()
            y_recv = layer._run_local_experts(x_recv, meta.recv_local_eids)
            if record_events:
                e3.record()
            y_slots = ep_combine(y_recv, meta, layer.ep_group)
            _ = combine_contiguous(y_slots.contiguous().view(T, K, H), topk_weights)
            if record_events:
                e4.record()
            disp_rows = T * K
            comb_rows = T * K
            my_r = dist.get_rank(layer.ep_group)
            peer_disp_rows = disp_rows - meta.send_splits[my_r]
            peer_comb_rows = sum(meta.recv_splits) - meta.recv_splits[my_r]
        elif comm_mode == "dedup":
            meta = build_ep_dedup_meta(topk_ids, expert_to_rank, global_to_local_eid, None, layer.ep_group)
            if record_events:
                e1.record()
            x_recv = ep_dispatch_dedup(x, meta, layer.ep_group)
            if record_events:
                e2.record()
            y_recv = layer._run_local_experts(x_recv, meta.recv_local_eids)
            if record_events:
                e3.record()
            y_slots = ep_combine_slot_from_dedup(y_recv, meta, layer.ep_group)
            _ = combine_contiguous(y_slots.contiguous().view(T, K, H), topk_weights)
            if record_events:
                e4.record()
            disp_rows = int(meta.send_tok_ids.numel())
            comb_rows = T * K
            my_r = dist.get_rank(layer.ep_group)
            peer_disp_rows = disp_rows - meta.tok_send_splits[my_r]
            peer_comb_rows = sum(meta.slot_recv_splits) - meta.slot_recv_splits[my_r]
        elif comm_mode == "prereduce":
            meta = build_ep_dedup_meta(topk_ids, expert_to_rank, global_to_local_eid, topk_weights, layer.ep_group)
            if record_events:
                e1.record()
            x_recv = ep_dispatch_dedup(x, meta, layer.ep_group)
            if record_events:
                e2.record()
            y_recv = layer._run_local_experts(x_recv, meta.recv_local_eids)
            if record_events:
                e3.record()
            _ = ep_combine_prereduce(y_recv, meta, T, layer.ep_group)
            if record_events:
                e4.record()
            disp_rows = int(meta.send_tok_ids.numel())
            comb_rows = int(meta.send_tok_ids.numel())
            my_r = dist.get_rank(layer.ep_group)
            peer_disp_rows = disp_rows - meta.tok_send_splits[my_r]
            peer_comb_rows = sum(meta.tok_recv_splits) - meta.tok_recv_splits[my_r]
        elif comm_mode == "ag_rs":
            ep_size = dist.get_world_size(layer.ep_group)
            my_r = dist.get_rank(layer.ep_group)
            dev = x.device
            if record_events:
                e1.record()  # 0 次变长元数据 A2A
            recv_x_all = torch.empty((ep_size * T, H), dtype=x.dtype, device=dev)
            recv_ids = torch.empty((ep_size * T, K), dtype=topk_ids.dtype, device=dev)
            recv_w = torch.empty((ep_size * T, K), dtype=torch.float32, device=dev)
            _all_gather_single(recv_x_all, x.contiguous(), group=layer.ep_group)
            _all_gather_single(recv_ids, topk_ids.contiguous(), group=layer.ep_group)
            _all_gather_single(recv_w, topk_weights.float().contiguous(), group=layer.ep_group)
            flat_ids = recv_ids.reshape(-1).long()
            local_slot_idx, = torch.nonzero(expert_to_rank[flat_ids] == my_r, as_tuple=True)
            local_tok_idx = local_slot_idx // K
            x_in = recv_x_all.index_select(0, local_tok_idx)
            local_eids = global_to_local_eid[flat_ids.index_select(0, local_slot_idx)].to(torch.int32)
            if record_events:
                e2.record()
            y_recv = layer._run_local_experts(x_in, local_eids)
            if record_events:
                e3.record()
            local_w = recv_w.reshape(-1).index_select(0, local_slot_idx)
            y_partial = torch.zeros((ep_size * T, H), dtype=torch.float32, device=dev)
            y_partial.index_add_(0, local_tok_idx, y_recv.float() * local_w.unsqueeze(-1))
            y_partial = y_partial.to(x.dtype)
            y_out = torch.empty((T, H), dtype=x.dtype, device=dev)
            _reduce_scatter_single(y_out, y_partial, op=dist.ReduceOp.SUM, group=layer.ep_group)
            if record_events:
                e4.record()
            disp_rows = ep_size * T
            comb_rows = ep_size * T
            peer_disp_rows = (ep_size - 1) * T
            peer_comb_rows = (ep_size - 1) * T
        else:
            raise ValueError(comm_mode)

        if not record_events:
            return None
        e4.synchronize()
        return (
            float(e0.elapsed_time(e1)),
            float(e1.elapsed_time(e2)),
            float(e2.elapsed_time(e3)),
            float(e3.elapsed_time(e4)),
            disp_rows,
            comb_rows,
            peer_disp_rows,
            peer_comb_rows,
        )

    for _ in range(warmup):
        _run_once(False)
    torch.cuda.synchronize(device)
    dist.barrier()

    m_s, d_s, c_s, cb_s = [], [], [], []
    disp_rows = comb_rows = peer_disp_rows = peer_comb_rows = 0
    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize(device)
        m, d, c, cb, disp_rows, comb_rows, peer_disp_rows, peer_comb_rows = _run_once(True)
        m_s.append(m)
        d_s.append(d)
        c_s.append(c)
        cb_s.append(cb)

    # 收集各卡本地 compute 中位耗时，直观看是否存在 straggler
    world_size = dist.get_world_size()
    local_c = torch.tensor([float(statistics.median(c_s))], dtype=torch.float32, device=device)
    all_c = [torch.empty_like(local_c) for _ in range(world_size)]
    dist.all_gather(all_c, local_c)
    per_rank_compute = [round(float(t.item()), 4) for t in all_c]

    disp_mib = disp_rows * H * elem_bytes / (1024.0 * 1024.0)
    comb_mib = comb_rows * H * elem_bytes / (1024.0 * 1024.0)
    peer_disp_mib = peer_disp_rows * H * elem_bytes / (1024.0 * 1024.0)
    peer_comb_mib = peer_comb_rows * H * elem_bytes / (1024.0 * 1024.0)
    return {
        "meta_ms": round(float(statistics.median(m_s)), 4),
        "dispatch_ms": round(float(statistics.median(d_s)), 4),
        "compute_ms_per_rank": per_rank_compute,
        "compute_max_ms": round(max(per_rank_compute), 4),
        "combine_ms": round(float(statistics.median(cb_s)), 4),
        "dispatch_mib": round(disp_mib, 4),
        "combine_mib": round(comb_mib, 4),
        "total_comm_mib": round(disp_mib + comb_mib, 4),
        "peer_dispatch_mib": round(peer_disp_mib, 4),
        "peer_combine_mib": round(peer_comb_mib, 4),
        "peer_total_comm_mib": round(peer_disp_mib + peer_comb_mib, 4),
    }


@torch.no_grad()
def run_exp0_nccl_baseline(
    rank: int, world_size: int, device: torch.device, quick: bool
) -> list[dict]:
    _r0_print("\n=== Exp 0: Standalone NCCL all_to_all_single Bandwidth & Latency ===")
    sizes_kb = [64, 4096] if quick else [4, 64, 512, 4096, 16384, 65536]
    warmup = 5 if quick else 15
    iters = 15 if quick else 50
    rows = []
    for kb in sizes_kb:
        n_bytes = kb * 1024
        n_elems = n_bytes // 2  # bf16
        n_elems = (n_elems // world_size) * world_size
        actual_bytes = n_elems * 2
        inp = torch.randn((n_elems,), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(inp)
        stats = _bench_distributed_fn(
            lambda: dist.all_to_all_single(out, inp), warmup, iters, device
        )
        med_s = stats["median_ms"] / 1000.0
        algbw = (actual_bytes / med_s) / 1e9
        peer_bw = algbw * (world_size - 1) / world_size
        row = {
            "size_kb": kb,
            "median_ms": stats["median_ms"],
            "p90_ms": stats["p90_ms"],
            "algbw_gbs": round(algbw, 3),
            "peer_unidir_bw_gbs": round(peer_bw, 3),
        }
        rows.append(row)
        _r0_print(
            f"  size={kb:6d} KB | med={row['median_ms']:7.4f} ms | p90={row['p90_ms']:7.4f} ms | "
            f"algbw={row['algbw_gbs']:6.2f} GB/s | peer_bw={row['peer_unidir_bw_gbs']:6.2f} GB/s"
        )
        del inp, out
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def run_exp1_three_way_comm(
    rank: int, world_size: int, device: torch.device, quick: bool
) -> list[dict]:
    _r0_print("\n=== Exp 1: Four-Way Comm Tradeoff (OLMoE E=64, K=8, H=2048, I=1024, BF16, Uniform) ===")
    E, K, H, I = 64, 8, 2048, 1024
    T_list = [16, 128] if quick else [1, 8, 32, 128, 512, 1024, 2048, 4096]
    warmup = 3 if quick else 15
    iters = 10 if quick else 50
    bd_iters = 5 if quick else 20

    plan = _make_static_plan(E, world_size, device)
    gen = torch.Generator(device=device).manual_seed(1001)
    w13_g = torch.randn((E, H, 2 * I), generator=gen, device=device, dtype=torch.bfloat16) * (H ** -0.5)
    w2_g = torch.randn((E, I, H), generator=gen, device=device, dtype=torch.bfloat16) * (I ** -0.5)

    # 先创建 layer 一次，后续不同 T 只更新 block_size 避免反复显存分配
    layer = EPMoELayer(E // world_size, H, I, block_size=16, dtype=torch.bfloat16, device=device)
    layer.load_from_global_weight(w13_g, w2_g, plan.expert_to_rank, plan.global_to_local_eid)

    results = []
    for T in T_list:
        B = 16 if T <= 32 else 32
        layer.block_size = B
        T_total = T * world_size
        sl = slice(rank * T, (rank + 1) * T)

        g_in = torch.Generator(device=device).manual_seed(2000 + T)
        x_g = torch.randn((T_total, H), generator=g_in, device=device, dtype=torch.bfloat16) * 0.5
        ids_g, w_g = _make_uniform_routing(T_total, E, K, device=device, seed=2000 + T)
        x_l, ids_l, w_l = x_g[sl].contiguous(), ids_g[sl].contiguous(), w_g[sl].contiguous()

        # 单卡参考（仅在 Rank 0 跑单卡计时 + 每卡都拿 y_ref 做精度/比特校验）
        y_ref_l = _single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B)[sl]
        if rank == 0:
            sg_total = _bench_single_gpu_fn(
                lambda: _single_gpu_w8_moe_infer(x_g, ids_g, w_g, w13_g, w2_g, block_size=B),
                warmup,
                iters,
                device,
            )
            sg_per_rank = _bench_single_gpu_fn(
                lambda: _single_gpu_w8_moe_infer(x_l, ids_l, w_l, w13_g, w2_g, block_size=B),
                warmup,
                iters,
                device,
            )
        else:
            sg_total = {"median_ms": 0.0, "p90_ms": 0.0}
            sg_per_rank = {"median_ms": 0.0, "p90_ms": 0.0}
        dist.barrier()

        entry: dict = {
            "T_per_rank": T,
            "T_total": T_total,
            "block_size": B,
            "single_gpu_total_batch": sg_total,
            "single_gpu_per_rank_batch": sg_per_rank,
            "modes": {},
        }

        for mode in ("slot", "dedup", "prereduce", "ag_rs"):
            y_ep = layer(x_l, ids_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode=mode)
            max_abs = float((y_ep.float() - y_ref_l.float()).abs().max().item())
            rel_l2 = float(
                ((y_ep.float() - y_ref_l.float()).norm() / y_ref_l.float().norm().clamp(min=1e-9)).item()
            )
            bit_flip_pct = float(100.0 * (y_ep != y_ref_l).float().mean().item())

            timing = _bench_distributed_fn(
                lambda m=mode: layer(
                    x_l, ids_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode=m
                ),
                warmup,
                iters,
                device,
            )
            bd = _bench_stage_breakdown(
                layer, x_l, ids_l, w_l, plan.expert_to_rank, plan.global_to_local_eid,
                mode, min(3, warmup), bd_iters, device,
            )
            entry["modes"][mode] = {
                **timing,
                "breakdown": bd,
                "vs_single_max_abs": round(max_abs, 6),
                "vs_single_rel_l2": round(rel_l2, 6),
                "vs_single_bit_flip_pct": round(bit_flip_pct, 3),
            }

        a_ms = entry["modes"]["slot"]["median_ms"]
        b_ms = entry["modes"]["dedup"]["median_ms"]
        c_ms = entry["modes"]["prereduce"]["median_ms"]
        d_ms = entry["modes"]["ag_rs"]["median_ms"]
        a_mb = entry["modes"]["slot"]["breakdown"]["peer_total_comm_mib"]
        b_mb = entry["modes"]["dedup"]["breakdown"]["peer_total_comm_mib"]
        c_mb = entry["modes"]["prereduce"]["breakdown"]["peer_total_comm_mib"]
        d_mb = entry["modes"]["ag_rs"]["breakdown"]["peer_total_comm_mib"]
        entry["speedup_dedup_vs_slot"] = round(a_ms / b_ms, 4)
        entry["speedup_prereduce_vs_slot"] = round(a_ms / c_ms, 4)
        entry["speedup_ag_rs_vs_slot"] = round(a_ms / d_ms, 4)

        _r0_print(
            f"  T={T:4d} (2T={T_total:4d}, B={B}) | 1GPU(2T)={sg_total['median_ms']:6.3f}ms | "
            f"A(slot)={a_ms:6.3f}ms ({a_mb:5.2f}MiB) | "
            f"B(dedup)={b_ms:6.3f}ms ({b_mb:5.2f}MiB, {a_ms/b_ms:.2f}x, diff={entry['modes']['dedup']['vs_single_max_abs']}) | "
            f"C(pre)={c_ms:6.3f}ms ({c_mb:5.2f}MiB, {a_ms/c_ms:.2f}x, flip={entry['modes']['prereduce']['vs_single_bit_flip_pct']:.1f}%) | "
            f"D(ag_rs)={d_ms:6.3f}ms ({d_mb:5.2f}MiB, {a_ms/d_ms:.2f}x, flip={entry['modes']['ag_rs']['vs_single_bit_flip_pct']:.1f}%)"
        )
        results.append(entry)
        del x_g, ids_g, w_g, x_l, ids_l, w_l, y_ref_l

    del layer, w13_g, w2_g
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_exp2_eplb_skew(
    rank: int, world_size: int, device: torch.device, quick: bool
) -> dict:
    _r0_print("\n=== Exp 2: EPLB Load Balancing Under Skewed Routing ===")
    E_log, H, I = 64, 2048, 1024
    num_redundant = 8
    warmup = 3 if quick else 15
    iters = 10 if quick else 50
    bd_iters = 5 if quick else 20

    gen = torch.Generator(device=device).manual_seed(3001)
    w13_log = torch.randn((E_log, H, 2 * I), generator=gen, device=device, dtype=torch.bfloat16) * (H ** -0.5)
    w2_log = torch.randn((E_log, I, H), generator=gen, device=device, dtype=torch.bfloat16) * (I ** -0.5)

    out = {"olmoe_k8_zipf": [], "single_hot_k2": []}

    # --- 2A: OLMoE K=8 Zipf alpha=1.2 ---
    _r0_print("  -- 2A: OLMoE (E=64, K=8, Zipf alpha=1.2, hotspots on Rank 0) --")
    T_list_2a = [32, 128] if quick else [16, 128, 512, 1024, 2048]
    # 用一份代表性历史窗口（T_hist=4096）拟合 EPLB 规划，模拟真实的低频离线重平衡
    hist_ids, _ = _make_zipf_routing(4096, E_log, 8, alpha=1.2, device=device, seed=3100)
    hist_loads = torch.bincount(hist_ids.reshape(-1).long(), minlength=E_log).float()
    plans_2a = {
        "static_64": _make_static_plan(E_log, world_size, device),
        "eplb_lpt_64": rebalance_experts(hist_loads, world_size, num_redundant=0, device=device),
        "eplb_red_72": rebalance_experts(hist_loads, world_size, num_redundant=num_redundant, device=device),
    }

    # 预先为 64 和 72 创建层并加载（控制峰值显存：逐个策略测试再释放）
    for comm_mode in (("dedup", "ag_rs") if quick else ("dedup", "prereduce", "ag_rs")):
        for T in T_list_2a:
            B = 16 if T <= 32 else 32
            T_total = T * world_size
            sl = slice(rank * T, (rank + 1) * T)
            g_in = torch.Generator(device=device).manual_seed(3200 + T)
            x_g = torch.randn((T_total, H), generator=g_in, device=device, dtype=torch.bfloat16) * 0.5
            ids_log_g, w_g = _make_zipf_routing(T_total, E_log, 8, alpha=1.2, device=device, seed=3200 + T)
            y_ref_l = _single_gpu_w8_moe_infer(x_g, ids_log_g, w_g, w13_log, w2_log, block_size=B)[sl]
            x_l, w_l = x_g[sl].contiguous(), w_g[sl].contiguous()

            row = {"T_per_rank": T, "T_total": T_total, "block_size": B, "comm_mode": comm_mode, "strategies": {}}
            for name, plan in plans_2a.items():
                ids_phy_g = remap_logical_to_physical(ids_log_g, plan)
                ids_phy_l = ids_phy_g[sl].contiguous()
                load_st = compute_rank_load_stats(ids_phy_g, plan)

                w13_phy, w2_phy = materialize_physical_weights(w13_log, w2_log, plan)
                layer = EPMoELayer(
                    plan.num_physical_experts // world_size, H, I,
                    block_size=B, dtype=torch.bfloat16, device=device,
                )
                layer.load_from_global_weight(w13_phy, w2_phy, plan.expert_to_rank, plan.global_to_local_eid)
                del w13_phy, w2_phy

                y_ep = layer(
                    x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode=comm_mode
                )
                max_abs = float((y_ep.float() - y_ref_l.float()).abs().max().item())
                timing = _bench_distributed_fn(
                    lambda: layer(
                        x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode=comm_mode
                    ),
                    warmup,
                    iters,
                    device,
                )
                bd = _bench_stage_breakdown(
                    layer, x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid,
                    comm_mode, min(3, warmup), bd_iters, device,
                )
                row["strategies"][name] = {
                    **timing,
                    "imbalance_ratio": round(load_st["imbalance_ratio"], 4),
                    "rank_loads": load_st["rank_loads"],
                    "compute_ms_per_rank": bd["compute_ms_per_rank"],
                    "vs_single_max_abs": round(max_abs, 6),
                }
                del layer
                torch.cuda.empty_cache()

            s_ms = row["strategies"]["static_64"]["median_ms"]
            l_ms = row["strategies"]["eplb_lpt_64"]["median_ms"]
            r_ms = row["strategies"]["eplb_red_72"]["median_ms"]
            row["speedup_lpt_vs_static"] = round(s_ms / l_ms, 4)
            row["speedup_red_vs_static"] = round(s_ms / r_ms, 4)
            out["olmoe_k8_zipf"].append(row)
            _r0_print(
                f"  [{comm_mode:9s}] T={T:4d} | "
                f"static={s_ms:6.3f}ms (imb={row['strategies']['static_64']['imbalance_ratio']:.2f}x, comp={row['strategies']['static_64']['compute_ms_per_rank']}) | "
                f"LPT={l_ms:6.3f}ms ({s_ms/l_ms:.2f}x, imb={row['strategies']['eplb_lpt_64']['imbalance_ratio']:.2f}x) | "
                f"LPT+8rep={r_ms:6.3f}ms ({s_ms/r_ms:.2f}x, imb={row['strategies']['eplb_red_72']['imbalance_ratio']:.2f}x, diff={row['strategies']['eplb_red_72']['vs_single_max_abs']})"
            )
            del x_g, ids_log_g, w_g, x_l, w_l, y_ref_l

    # --- 2B: K=2 单极热专家（展示纯 LPT 理论下界 vs 冗余副本拆卡突破） ---
    _r0_print("  -- 2B: Single-Hot Extreme Skew (E=64, K=2, 75% tokens hit expert 0) --")
    T_list_2b = [128] if quick else [128, 512, 1024, 2048]
    hist_hot, _ = _make_single_hot_k2_routing(4096, E_log, hot_prob=0.75, device=device, seed=3300)
    loads_hot = torch.bincount(hist_hot.reshape(-1).long(), minlength=E_log).float()
    plans_2b = {
        "static_64": _make_static_plan(E_log, world_size, device),
        "eplb_lpt_64": rebalance_experts(loads_hot, world_size, num_redundant=0, device=device),
        "eplb_red_72": rebalance_experts(loads_hot, world_size, num_redundant=num_redundant, device=device),
    }

    for T in T_list_2b:
        B = 32
        T_total = T * world_size
        sl = slice(rank * T, (rank + 1) * T)
        g_in = torch.Generator(device=device).manual_seed(3400 + T)
        x_g = torch.randn((T_total, H), generator=g_in, device=device, dtype=torch.bfloat16) * 0.5
        ids_log_g, w_g = _make_single_hot_k2_routing(T_total, E_log, hot_prob=0.75, device=device, seed=3400 + T)
        y_ref_l = _single_gpu_w8_moe_infer(x_g, ids_log_g, w_g, w13_log, w2_log, block_size=B)[sl]
        x_l, w_l = x_g[sl].contiguous(), w_g[sl].contiguous()

        row = {"T_per_rank": T, "T_total": T_total, "block_size": B, "comm_mode": "dedup", "strategies": {}}
        for name, plan in plans_2b.items():
            ids_phy_g = remap_logical_to_physical(ids_log_g, plan)
            ids_phy_l = ids_phy_g[sl].contiguous()
            load_st = compute_rank_load_stats(ids_phy_g, plan)

            w13_phy, w2_phy = materialize_physical_weights(w13_log, w2_log, plan)
            layer = EPMoELayer(
                plan.num_physical_experts // world_size, H, I,
                block_size=B, dtype=torch.bfloat16, device=device,
            )
            layer.load_from_global_weight(w13_phy, w2_phy, plan.expert_to_rank, plan.global_to_local_eid)
            del w13_phy, w2_phy

            y_ep = layer(
                x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode="dedup"
            )
            max_abs = float((y_ep.float() - y_ref_l.float()).abs().max().item())
            timing = _bench_distributed_fn(
                lambda: layer(
                    x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode="dedup"
                ),
                warmup,
                iters,
                device,
            )
            bd = _bench_stage_breakdown(
                layer, x_l, ids_phy_l, w_l, plan.expert_to_rank, plan.global_to_local_eid,
                "dedup", min(3, warmup), bd_iters, device,
            )
            row["strategies"][name] = {
                **timing,
                "imbalance_ratio": round(load_st["imbalance_ratio"], 4),
                "rank_loads": load_st["rank_loads"],
                "compute_ms_per_rank": bd["compute_ms_per_rank"],
                "vs_single_max_abs": round(max_abs, 6),
            }
            del layer
            torch.cuda.empty_cache()

        s_ms = row["strategies"]["static_64"]["median_ms"]
        l_ms = row["strategies"]["eplb_lpt_64"]["median_ms"]
        r_ms = row["strategies"]["eplb_red_72"]["median_ms"]
        row["speedup_lpt_vs_static"] = round(s_ms / l_ms, 4)
        row["speedup_red_vs_lpt"] = round(l_ms / r_ms, 4)
        row["speedup_red_vs_static"] = round(s_ms / r_ms, 4)
        out["single_hot_k2"].append(row)
        _r0_print(
            f"  [dedup-K2 ] T={T:4d} | "
            f"static={s_ms:6.3f}ms (imb={row['strategies']['static_64']['imbalance_ratio']:.2f}x) | "
            f"LPT={l_ms:6.3f}ms (imb={row['strategies']['eplb_lpt_64']['imbalance_ratio']:.2f}x) | "
            f"LPT+8rep={r_ms:6.3f}ms ({l_ms/r_ms:.2f}x vs LPT, imb={row['strategies']['eplb_red_72']['imbalance_ratio']:.2f}x, diff={row['strategies']['eplb_red_72']['vs_single_max_abs']})"
        )
        del x_g, ids_log_g, w_g, x_l, w_l, y_ref_l

    del w13_log, w2_log
    torch.cuda.empty_cache()
    return out


def run_exp3_training_step(
    rank: int, world_size: int, device: torch.device, quick: bool
) -> list[dict]:
    _r0_print("\n=== Exp 3: Training Forward+Backward (OLMoE E=64, K=8, H=2048, I=1024, BF16) ===")
    E, K, H, I = 64, 8, 2048, 1024
    T_list = [64] if quick else [128, 512]
    warmup = 2 if quick else 8
    iters = 6 if quick else 25

    plan = _make_static_plan(E, world_size, device)
    layer = EPMoELayer(E // world_size, H, I, block_size=32, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        layer.w13.normal_(0.0, H ** -0.5)
        layer.w2.normal_(0.0, I ** -0.5)

    rows = []
    for T in T_list:
        B = 16 if T <= 64 else 32
        layer.block_size = B
        g_in = torch.Generator(device=device).manual_seed(4000 + T + rank)
        x_base = torch.randn((T, H), generator=g_in, device=device, dtype=torch.bfloat16) * 0.5
        ids_l, w_l = _make_uniform_routing(T, E, K, device=device, seed=4000 + T + rank)
        grad_out = torch.randn((T, H), generator=g_in, device=device, dtype=torch.bfloat16) * 0.5

        row = {"T_per_rank": T, "T_total": T * world_size, "block_size": B, "modes": {}}
        for mode in ("slot", "dedup"):
            def _step(m=mode):
                layer.zero_grad(set_to_none=True)
                x = x_base.detach().requires_grad_(True)
                y = layer(x, ids_l, w_l, plan.expert_to_rank, plan.global_to_local_eid, comm_mode=m)
                y.backward(grad_out)

            stats = _bench_distributed_fn(_step, warmup, iters, device)
            row["modes"][mode] = stats

        a_ms = row["modes"]["slot"]["median_ms"]
        b_ms = row["modes"]["dedup"]["median_ms"]
        row["speedup_dedup_vs_slot"] = round(a_ms / b_ms, 4)
        rows.append(row)
        _r0_print(
            f"  Train T={T:4d} (2T={T*world_size:4d}) | "
            f"A(slot)={a_ms:6.3f}ms | B(dedup)={b_ms:6.3f}ms ({a_ms/b_ms:.2f}x)"
        )
        del x_base, ids_l, w_l, grad_out

    del layer
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="W9 Dual-GPU EP=2 & EPLB Benchmark")
    parser.add_argument("--quick", action="store_true", help="快速干跑验证模式（低显存、<30s）")
    parser.add_argument("--skip-train", action="store_true", help="跳过 Exp 3 训练前反向计时")
    parser.add_argument(
        "--out",
        type=str,
        default="docs/evidence/w9_ep2/bench_ep2_results.json",
        help="结果 JSON 输出路径",
    )
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    try:
        dist.init_process_group(backend="nccl", device_id=device, timeout=timedelta(seconds=120))
    except TypeError:
        dist.init_process_group(backend="nccl", timeout=timedelta(seconds=120))
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2, f"需要至少 2 张 GPU，当前 world_size={world_size}"

        gpu_name = torch.cuda.get_device_name(device)
        nccl_ver = ".".join(str(x) for x in torch.cuda.nccl.version())
        _r0_print(
            f"W9 EP={world_size} Benchmark | GPU={gpu_name} | "
            f"PyTorch={torch.__version__} | Triton={triton.__version__} | NCCL={nccl_ver} | "
            f"quick={args.quick}"
        )

        topo = _get_topo_text() if rank == 0 else ""
        exp0 = run_exp0_nccl_baseline(rank, world_size, device, args.quick)
        exp1 = run_exp1_three_way_comm(rank, world_size, device, args.quick)
        exp2 = run_exp2_eplb_skew(rank, world_size, device, args.quick)
        exp3 = [] if args.skip_train else run_exp3_training_step(rank, world_size, device, args.quick)

        if rank == 0:
            payload = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "quick": args.quick,
                "env": {
                    "gpu_name": gpu_name,
                    "world_size": world_size,
                    "torch_version": torch.__version__,
                    "triton_version": triton.__version__,
                    "cuda_version": torch.version.cuda,
                    "nccl_version": nccl_ver,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "nvidia_smi_topo": topo,
                },
                "exp0_nccl_a2a": exp0,
                "exp1_three_way_comm": exp1,
                "exp2_eplb_skew": exp2,
                "exp3_training_step": exp3,
            }
            out_dir = os.path.dirname(os.path.abspath(args.out))
            os.makedirs(out_dir, exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            print(f"\nSaved benchmark results -> {args.out}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
