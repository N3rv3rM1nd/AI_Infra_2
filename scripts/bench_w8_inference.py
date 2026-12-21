"""W8 三层四方推理基准、跨批一致性探针、Profiler 拆解与版本快照脚本.

覆盖四方对照:
  - vanilla    : vLLM 0.31.0 默认 TritonExperts (VLLM_BATCH_INVARIANT=0)
  - vanilla_bi : vLLM 0.31.0 官方 Batch-Invariant 模式 (VLLM_BATCH_INVARIANT=1)
  - fast       : 路径 A2 DeterministicCombineTritonExperts (窄边界 FP32 确定性合并)
  - full       : 路径 B CustomFullTritonExperts (全链路自研重排 + Grouped GEMM + 确定性合并)

覆盖三层测量 + Profiler + 版本快照:
  - L1 (算子层)   : combine (moe_sum vs combine_contiguous vs combine_tokens_v2)
                    与 layout (moe_align_block_size vs build_gpu_layout [+ permute_rows])
  - L2 (单 MoE 层): OLMoE 真实尺寸 (E=64,K=8,H=2048,I=1024,BF16) 冷 L2 Eager & CUDA Graph 延迟
                    + 跨 batch (T=1 vs T=17 vs T=128) 位级 Batch-Invariance 探针
  - Profile       : 稳态单层 CUDA kernel 数、D2H/H2D/Memset 计数与 Top kernel GPU 耗时拆解
  - L3 (7B 整模型): allenai/OLMoE-1B-7B-0924 严格三段计时 (load/capture -> JIT warmup -> steady-state)
                    覆盖 Decode (B=1, B=8, max_tokens=128) 与 Prefill (长输入 max_tokens=1)
                    + 7B 整模型 B=1 vs B=8 首步 logprob 跨批漂移探针
  - Snapshot      : 自动嵌入 git commit / diff 元数据，可选打包源码快照至 docs/evidence/w8_snapshots/

用法示例:
  # 1. 免租卡小显存冒烟自检 (< 500 MiB VRAM)
  PYTHONPATH=. .venv/bin/python scripts/bench_w8_inference.py --smoke --suite l1,l2,profile --tag w8-v0-smoke

  # 2. 独占 4090 快速算子/单层剖析循环 (~30s)
  PYTHONPATH=. .venv/bin/python scripts/bench_w8_inference.py --suite l1,l2,profile --tag w8-v0-baseline --save-snapshot --out-json docs/evidence/w8_v0_l1_l2.json

  # 3. 独占 4090 正式四方两轮正反交错全套基准 (L1 + L2 + L3)
  VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=. .venv/bin/python scripts/bench_w8_inference.py --suite l1,l2,l3 --rounds 2 --tag w8-v0-baseline --save-snapshot --out-json docs/evidence/w8_v0_full_4090.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# 单进程模式保证 adapter 挂载与调用计数准确
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_MODES = ("vanilla", "vanilla_bi", "fast", "full")

DECODE_PROMPTS_8 = [
    "The capital of France is",
    "In Python, a function to compute Fibonacci numbers is:\ndef fib(n):\n",
    "Mixture of Experts (MoE) models improve efficiency by",
    "Explain the difference between L1 cache, L2 cache, and HBM on modern GPUs:",
    "To implement a deterministic parallel reduction in floating-point arithmetic, one must",
    "In distributed deep learning, All-to-All communication in Expert Parallelism",
    "The roofline performance model characterizes a kernel by its arithmetic intensity, defined as",
    "CUDA Graphs reduce CPU launch overhead during autoregressive decoding by",
]


def _configure_hf_env(hf_home: str | None) -> None:
    if hf_home:
        os.environ["HF_HOME"] = hf_home
        return
    if "HF_HOME" in os.environ:
        return
    lab_cache = Path("/data/hejiarui/.cache/huggingface")
    if lab_cache.exists():
        os.environ["HF_HOME"] = str(lab_cache)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _git_cmd(*args: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_env_and_version_meta(tag: str, save_snapshot: bool) -> dict:
    import torch

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    commit = _git_cmd("rev-parse", "HEAD")
    branch = _git_cmd("rev-parse", "--abbrev-ref", "HEAD")
    status = _git_cmd("status", "-s")
    diff_stat = _git_cmd("diff", "--stat")

    snapshot_file = None
    if save_snapshot:
        snap_dir = REPO_ROOT / "docs" / "evidence" / "w8_snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        tar_path = snap_dir / f"{tag}_{ts}_{commit[:7]}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel in ("ops", "adapters", "scripts", "tests", "models", "reference"):
                p = REPO_ROOT / rel
                if p.exists():
                    tf.add(p, arcname=rel)
        diff_full = _git_cmd("diff")
        if diff_full and diff_full != "unknown":
            (snap_dir / f"{tag}_{ts}_{commit[:7]}.patch").write_text(
                diff_full, encoding="utf-8"
            )
        snapshot_file = str(tar_path.relative_to(REPO_ROOT))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cap = (
        ".".join(map(str, torch.cuda.get_device_capability(0)))
        if torch.cuda.is_available()
        else "n/a"
    )
    total_mem_mib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    import triton
    import vllm

    return {
        "tag": tag,
        "timestamp": ts,
        "git_branch": branch,
        "git_commit": commit,
        "git_status_short": status,
        "git_diff_stat": diff_stat,
        "snapshot_archive": snapshot_file,
        "gpu_name": gpu_name,
        "sm_capability": cap,
        "gpu_total_mem_mib": total_mem_mib,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "vllm_version": vllm.__version__,
    }


class _L2Flusher:
    """96 MiB 缓冲清零 (> RTX 4090 72 MB L2)，确保每次微基准迭代处于真实冷 L2 状态."""

    def __init__(self, enabled: bool = True, size_mib: int = 96):
        import torch

        self.enabled = enabled and torch.cuda.is_available()
        self.buf = (
            torch.empty(
                (size_mib * 1024 * 1024 // 4,), device="cuda", dtype=torch.int32
            )
            if self.enabled
            else None
        )

    def flush(self) -> None:
        if self.enabled and self.buf is not None:
            self.buf.zero_()


def _summarize_us(samples_ms: list[float]) -> dict:
    us = sorted(x * 1000.0 for x in samples_ms)
    n = len(us)
    med = statistics.median(us)
    mean = statistics.fmean(us)
    q25 = us[max(0, int(0.25 * (n - 1)))]
    q75 = us[min(n - 1, int(0.75 * (n - 1)))]
    return {
        "median_us": round(med, 2),
        "iqr_us": round(q75 - q25, 2),
        "mean_us": round(mean, 2),
        "min_us": round(us[0], 2),
        "n": n,
    }


def _time_cuda_fn(
    fn, warmup: int, iters: int, flusher: _L2Flusher, use_cudagraph: bool = False
) -> dict:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    target = fn
    if use_cudagraph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        target = g.replay
        for _ in range(3):
            target()
        torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flusher.flush()
        starts[i].record()
        target()
        ends[i].record()
    torch.cuda.synchronize()
    samples_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return _summarize_us(samples_ms)


# ============================================================================
# L1: 算子/子组件微基准 (Combine & Layout/Permute)
# ============================================================================
def run_l1_benchmark(smoke: bool, flush_l2: bool) -> dict:
    import torch
    from vllm._custom_ops import moe_sum as vllm_moe_sum
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size as vllm_moe_align_block_size,
    )
    from ops.triton.combine import combine_contiguous, combine_tokens_v2
    from ops.triton.permute import permute_rows
    from ops.triton.pipeline import build_gpu_layout

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    E, K, H, B = (16, 4, 256, 16) if smoke else (64, 8, 2048, 16)
    t_list = [1, 4, 16, 64] if smoke else [1, 4, 8, 32, 128, 512, 2048]
    warmup = 3 if smoke else 10
    iters = 8 if smoke else 40
    flusher = _L2Flusher(enabled=flush_l2, size_mib=32 if smoke else 96)

    results = {"dims": {"E": E, "K": K, "H": H, "B": B}, "rows": []}
    g = torch.Generator(device=dev).manual_seed(20261218)

    for T in t_list:
        probs = torch.softmax(
            torch.randn((T, E), device=dev, dtype=torch.float32, generator=g), dim=-1
        )
        tw, ti = torch.topk(probs, k=K, dim=-1)
        ti = ti.to(torch.int32)
        x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
        z_contig = torch.randn((T, K, H), device=dev, dtype=dtype, generator=g) * 0.5
        out = torch.empty((T, H), device=dev, dtype=dtype)

        layout = build_gpu_layout(ti, B, E)
        m_cap = layout.perm.shape[0]
        zp = torch.randn((m_cap, H), device=dev, dtype=dtype, generator=g) * 0.5
        xp = torch.empty((m_cap, H), device=dev, dtype=dtype)

        t_vllm_sum = _time_cuda_fn(
            lambda: vllm_moe_sum(z_contig, out), warmup, iters, flusher, use_cudagraph=True
        )
        t_comb_contig_unw = _time_cuda_fn(
            lambda: combine_contiguous(z_contig, a=None, Y=out), warmup, iters, flusher, use_cudagraph=True
        )
        t_comb_contig_w = _time_cuda_fn(
            lambda: combine_contiguous(z_contig, a=tw, Y=out), warmup, iters, flusher, use_cudagraph=True
        )
        t_comb_v2 = _time_cuda_fn(
            lambda: combine_tokens_v2(zp, layout.pos, tw, Y=out), warmup, iters, flusher, use_cudagraph=True
        )
        t_vllm_align = _time_cuda_fn(
            lambda: vllm_moe_align_block_size(ti, B, E), warmup, iters, flusher, use_cudagraph=True
        )
        t_our_layout = _time_cuda_fn(
            lambda: build_gpu_layout(ti, B, E), warmup, iters, flusher, use_cudagraph=True
        )

        def _layout_plus_perm():
            ly = build_gpu_layout(ti, B, E)
            permute_rows(x, ly.perm, K, out=xp, tk_pad_tensor=ly.tk_pad)

        t_our_layout_perm = _time_cuda_fn(_layout_plus_perm, warmup, iters, flusher, use_cudagraph=True)

        row = {
            "T": T,
            "vllm_moe_sum_us": t_vllm_sum["median_us"],
            "combine_contiguous_unweighted_us": t_comb_contig_unw["median_us"],
            "combine_contiguous_weighted_us": t_comb_contig_w["median_us"],
            "combine_tokens_v2_us": t_comb_v2["median_us"],
            "vllm_align_us": t_vllm_align["median_us"],
            "our_build_layout_us": t_our_layout["median_us"],
            "our_layout_plus_permute_us": t_our_layout_perm["median_us"],
        }
        print(
            f"[L1 T={T:4d}] moe_sum={row['vllm_moe_sum_us']:6.1f}us | "
            f"comb_contig(w)={row['combine_contiguous_weighted_us']:6.1f}us | "
            f"comb_v2={row['combine_tokens_v2_us']:6.1f}us | "
            f"vllm_align={row['vllm_align_us']:6.1f}us vs our_layout={row['our_build_layout_us']:6.1f}us"
        )
        results["rows"].append(row)

    return results


# ============================================================================
# L2 & Profile Worker (独立子进程运行单一 mode，精确隔离 VLLM_BATCH_INVARIANT)
# ============================================================================
def _make_moe_kernel_for_current_process(
    mode: str, E: int, K: int, H: int, I: int, dtype
):
    import torch
    import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _method
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.v1.worker.workspace import init_workspace_manager
    from adapters.vllm_moe_adapter import install_adapter, uninstall_adapter

    init_workspace_manager(torch.device("cuda"))
    uninstall_adapter()
    if mode in ("fast", "full"):
        install_adapter(mode=mode)

    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=1,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0,
        sp_size=1, use_ep=False, all2all_backend="naive", enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=K,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel_cfg,
        in_dtype=dtype,
    )
    quant_cfg = FusedMoEQuantConfig.make()
    kernel = _method.make_unquantized_moe_kernel(
        quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts
    )
    return kernel, MoEActivation.SILU, uninstall_adapter


def _worker_l2_single_mode(mode: str, smoke: bool, flush_l2: bool) -> dict:
    import torch
    import vllm.envs as envs

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    E, K, H, I = (16, 4, 256, 512) if smoke else (64, 8, 2048, 1024)
    t_list = [1, 4, 16, 64] if smoke else [1, 4, 8, 16, 32, 128, 512, 2048]
    warmup = 3 if smoke else 10
    iters = 8 if smoke else 35
    flusher = _L2Flusher(enabled=flush_l2, size_mib=32 if smoke else 96)

    kernel, act, cleanup = _make_moe_kernel_for_current_process(mode, E, K, H, I, dtype)
    try:
        g = torch.Generator(device=dev).manual_seed(777)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.04
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.04

        # 1. Batch-Invariance 探针: 同一 token 在 T=1 vs T=17 vs T=128 (或 64) 下的输出位级差
        probe_x = torch.randn((1, H), device=dev, dtype=dtype, generator=g) * 0.5
        probe_p = torch.softmax(
            torch.randn((1, E), device=dev, dtype=torch.float32, generator=g), dim=-1
        )
        probe_tw, probe_ti = torch.topk(probe_p, k=K, dim=-1)
        probe_ti = probe_ti.to(torch.int32)

        y_t1_a = kernel.apply(
            probe_x.clone(), w1, w2, probe_tw.clone(), probe_ti.clone(), act, E, None, False
        ).clone()
        y_t1_b = kernel.apply(
            probe_x.clone(), w1, w2, probe_tw.clone(), probe_ti.clone(), act, E, None, False
        ).clone()
        repeat_bitwise = bool(torch.equal(y_t1_a, y_t1_b))

        bi_checks = {}
        bi_targets = ((17, 9), (64, 37)) if smoke else ((17, 9), (128, 37), (512, 211))
        for big_t, slot in bi_targets:
            bx = torch.randn((big_t, H), device=dev, dtype=dtype, generator=g) * 0.5
            bp = torch.softmax(
                torch.randn((big_t, E), device=dev, dtype=torch.float32, generator=g),
                dim=-1,
            )
            btw, bti = torch.topk(bp, k=K, dim=-1)
            bti = bti.to(torch.int32)
            bx[slot] = probe_x[0]
            btw[slot] = probe_tw[0]
            bti[slot] = probe_ti[0]
            by = kernel.apply(bx, w1, w2, btw, bti, act, E, None, False)
            diff = float((y_t1_a[0].float() - by[slot].float()).abs().max().item())
            bi_checks[f"T1_vs_T{big_t}"] = {
                "bitwise_equal": bool(torch.equal(y_t1_a[0], by[slot])),
                "max_abs_diff": diff,
            }

        # 2. 各 T 档位 Eager & CUDA Graph 重放计时
        latencies = []
        for T in t_list:
            x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
            probs = torch.softmax(
                torch.randn((T, E), device=dev, dtype=torch.float32, generator=g), dim=-1
            )
            tw, ti = torch.topk(probs, k=K, dim=-1)
            ti = ti.to(torch.int32)

            eager_stat = _time_cuda_fn(
                lambda: kernel.apply(x, w1, w2, tw, ti, act, E, None, False),
                warmup,
                iters,
                flusher,
            )

            cg_us = None
            if T <= 64:
                # 录制单层 CUDA Graph，剥离 Python 发射开销（对齐 vLLM Decode 实况）
                for _ in range(3):
                    _ = kernel.apply(x, w1, w2, tw, ti, act, E, None, False)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _ = kernel.apply(x, w1, w2, tw, ti, act, E, None, False)
                torch.cuda.synchronize()
                cg_stat = _time_cuda_fn(lambda: graph.replay(), warmup, iters, flusher)
                cg_us = cg_stat["median_us"]

            latencies.append(
                {
                    "T": T,
                    "eager_median_us": eager_stat["median_us"],
                    "eager_iqr_us": eager_stat["iqr_us"],
                    "cudagraph_median_us": cg_us,
                }
            )

        return {
            "mode": mode,
            "vllm_batch_invariant_env": bool(envs.VLLM_BATCH_INVARIANT),
            "dims": {"E": E, "K": K, "H": H, "I": I},
            "repeat_bitwise_T1": repeat_bitwise,
            "batch_invariance": bi_checks,
            "latencies": latencies,
        }
    finally:
        cleanup()


def _worker_profile_single_mode(mode: str, smoke: bool) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    E, K, H, I = (16, 4, 256, 512) if smoke else (64, 8, 2048, 1024)
    t_targets = [1, 16] if smoke else [1, 8, 512]

    kernel, act, cleanup = _make_moe_kernel_for_current_process(mode, E, K, H, I, dtype)
    try:
        g = torch.Generator(device=dev).manual_seed(888)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.04
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.04

        prof_rows = []
        for T in t_targets:
            x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
            probs = torch.softmax(
                torch.randn((T, E), device=dev, dtype=torch.float32, generator=g), dim=-1
            )
            tw, ti = torch.topk(probs, k=K, dim=-1)
            ti = ti.to(torch.int32)

            for _ in range(5):
                _ = kernel.apply(x, w1, w2, tw, ti, act, E, None, False)
            torch.cuda.synchronize()

            n_rep = 5
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(n_rep):
                    _ = kernel.apply(x, w1, w2, tw, ti, act, E, None, False)
                torch.cuda.synchronize()

            d2h = sum(e.count for e in prof.key_averages() if "DtoH" in e.key)
            h2d = sum(e.count for e in prof.key_averages() if "HtoD" in e.key)
            memsets = sum(
                e.count
                for e in prof.key_averages()
                if "Memset" in e.key or "cudaMemset" in e.key
            )

            cpu_op_prefixes = ("aten::", "_C::", "_moe_C::", "ProfilerStep", "cudaLaunch")
            cuda_kernels = []
            for e in prof.key_averages():
                dev_us = float(getattr(e, "self_device_time_total", 0.0))
                if dev_us > 0 and not e.key.startswith(cpu_op_prefixes):
                    cuda_kernels.append(
                        {
                            "name": e.key[:90],
                            "calls_per_iter": round(e.count / n_rep, 2),
                            "device_us_per_iter": round(dev_us / n_rep, 2),
                        }
                    )
            cuda_kernels.sort(key=lambda item: item["device_us_per_iter"], reverse=True)
            total_kernel_calls = round(
                sum(k["calls_per_iter"] for k in cuda_kernels), 2
            )
            total_dev_us = round(
                sum(k["device_us_per_iter"] for k in cuda_kernels), 2
            )

            prof_rows.append(
                {
                    "T": T,
                    "cuda_kernel_calls_per_layer": total_kernel_calls,
                    "total_device_us_per_layer": total_dev_us,
                    "d2h_total": d2h,
                    "h2d_total": h2d,
                    "memset_calls_per_layer": round(memsets / n_rep, 2),
                    "top_kernels": cuda_kernels[:12],
                }
            )

        return {"mode": mode, "dims": {"E": E, "K": K, "H": H, "I": I}, "profiles": prof_rows}
    finally:
        cleanup()


# ============================================================================
# L3 Worker: 7B OLMoE 整模型三段计时 + 跨批一致性探针
# ============================================================================
def _worker_l3_single_mode(
    mode: str,
    model_name: str,
    enforce_eager: bool,
    gpu_mem_util: float,
    max_model_len: int,
    max_num_batched_tokens: int,
    decode_tokens: int,
    steady_iters: int,
) -> dict:
    import torch
    import vllm.envs as envs
    from vllm import LLM, SamplingParams
    from adapters.vllm_moe_adapter import (
        get_adapter_stats,
        install_adapter,
        reset_adapter_stats,
        uninstall_adapter,
    )

    reset_adapter_stats()
    uninstall_adapter()
    if mode in ("fast", "full"):
        install_adapter(mode=mode)

    # Phase 1: 模型加载 + torch.compile + CUDA Graph 捕获
    t0 = time.perf_counter()
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=16,
        disable_log_stats=True,
    )
    torch.cuda.synchronize()
    load_and_capture_s = time.perf_counter() - t0
    stats_after_load = get_adapter_stats()
    patched_count = stats_after_load["patched_count"]

    # 构造长 Prefill 工作负载 (~250-350 tokens x 4 条, 安全落入 max_model_len=2048)
    long_block = (
        "Mixture of Experts architectures decouple parameter count from per-token "
        "FLOPs through sparse top-k routing and deterministic weighted reductions. "
    ) * 16
    prefill_prompts = [f"[Doc {i}] {long_block} Summary:" for i in range(4)]

    # Phase 2: 显式 Triton JIT Warmup (覆盖单条、8 条混批及长 Prefill 所有 constexpr 分支!)
    t_w0 = time.perf_counter()
    sp_warm = SamplingParams(temperature=0.0, max_tokens=8)
    _ = llm.generate(DECODE_PROMPTS_8[:1], sp_warm, use_tqdm=False)
    _ = llm.generate(DECODE_PROMPTS_8, sp_warm, use_tqdm=False)
    _ = llm.generate(prefill_prompts, SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
    torch.cuda.synchronize()
    jit_warmup_s = time.perf_counter() - t_w0

    # 清零计数器，仅统计稳态
    reset_adapter_stats()
    if mode in ("fast", "full"):
        install_adapter(mode=mode)

    # Phase 3A: 稳态单流 Decode (B=1, max_tokens=decode_tokens)
    sp_dec = SamplingParams(temperature=0.0, max_tokens=decode_tokens, ignore_eos=True)
    b1_times = []
    for _ in range(steady_iters):
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        out_b1 = llm.generate(DECODE_PROMPTS_8[:1], sp_dec, use_tqdm=False)
        torch.cuda.synchronize()
        b1_times.append(time.perf_counter() - ts0)
    b1_gen_toks = len(out_b1[0].outputs[0].token_ids)
    b1_med_s = statistics.median(b1_times)

    # Phase 3B: 稳态混批 Decode (B=8, max_tokens=decode_tokens)
    b8_times = []
    for _ in range(steady_iters):
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        out_b8 = llm.generate(DECODE_PROMPTS_8, sp_dec, use_tqdm=False)
        torch.cuda.synchronize()
        b8_times.append(time.perf_counter() - ts0)
    b8_gen_toks = sum(len(o.outputs[0].token_ids) for o in out_b8)
    b8_med_s = statistics.median(b8_times)

    # Phase 3C: 稳态长输入 Prefill (B=4 长文本, max_tokens=1)
    sp_pre = SamplingParams(temperature=0.0, max_tokens=1)
    pre_times = []
    for _ in range(steady_iters):
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        out_pre = llm.generate(prefill_prompts, sp_pre, use_tqdm=False)
        torch.cuda.synchronize()
        pre_times.append(time.perf_counter() - ts0)
    pre_in_toks = sum(len(o.prompt_token_ids) for o in out_pre)
    pre_med_s = statistics.median(pre_times)

    stats_steady = get_adapter_stats()
    stats_steady["patched_count"] = patched_count

    # Phase 3D: 7B 整模型跨批一致性探针 (Prompt 2 在 B=1 vs B=8 混批下的 step-0 logprob 漂移 + 24-tok 质量快照)
    sp_probe = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
    solo = llm.generate([DECODE_PROMPTS_8[2]], sp_probe, use_tqdm=False)[0].outputs[0]
    batched = llm.generate(DECODE_PROMPTS_8, sp_probe, use_tqdm=False)[2].outputs[0]
    solo_tid = solo.token_ids[0]
    solo_lp = float(solo.logprobs[0][solo_tid].logprob)
    batched_entry = batched.logprobs[0].get(solo_tid)
    batched_lp = (
        float(batched_entry.logprob) if batched_entry is not None else float("nan")
    )

    sp_qual = SamplingParams(temperature=0.0, max_tokens=24, logprobs=5)
    qual_outs = llm.generate(DECODE_PROMPTS_8[:3], sp_qual, use_tqdm=False)
    records = []
    for p, o in zip(DECODE_PROMPTS_8[:3], qual_outs):
        comp = o.outputs[0]
        lps = [
            float(lp_d[tid].logprob)
            for tid, lp_d in zip(comp.token_ids, comp.logprobs or [])
        ]
        records.append(
            {
                "prompt": p,
                "text": comp.text,
                "token_ids": list(comp.token_ids),
                "top1_logprobs": lps,
            }
        )

    uninstall_adapter()
    return {
        "mode": mode,
        "vllm_batch_invariant_env": bool(envs.VLLM_BATCH_INVARIANT),
        "enforce_eager": enforce_eager,
        "load_and_capture_s": round(load_and_capture_s, 3),
        "jit_warmup_s": round(jit_warmup_s, 3),
        "decode_b1": {
            "median_s": round(b1_med_s, 4),
            "all_s": [round(x, 4) for x in b1_times],
            "output_tokens": b1_gen_toks,
            "tok_per_s": round(b1_gen_toks / b1_med_s, 2),
            "approx_tpot_ms": round((b1_med_s / max(1, b1_gen_toks)) * 1000.0, 3),
        },
        "decode_b8": {
            "median_s": round(b8_med_s, 4),
            "all_s": [round(x, 4) for x in b8_times],
            "output_tokens": b8_gen_toks,
            "tok_per_s": round(b8_gen_toks / b8_med_s, 2),
            "approx_step_ms": round((b8_med_s / max(1, decode_tokens)) * 1000.0, 3),
        },
        "prefill_b4": {
            "median_s": round(pre_med_s, 4),
            "all_s": [round(x, 4) for x in pre_times],
            "input_tokens": pre_in_toks,
            "input_tok_per_s": round(pre_in_toks / pre_med_s, 2),
        },
        "e2e_batch_invariance_probe": {
            "solo_top1_token": solo_tid,
            "batched_top1_token": batched.token_ids[0],
            "same_top1_token": solo_tid == batched.token_ids[0],
            "solo_logprob": solo_lp,
            "batched_logprob": batched_lp,
            "abs_logprob_drift_B1_vs_B8": abs(solo_lp - batched_lp),
        },
        "stats_after_load": stats_after_load,
        "stats_steady": stats_steady,
        "quality_records": records,
    }


# ============================================================================
# 子进程调度器 (确保 VLLM_BATCH_INVARIANT 与 CUDA Context 绝对干净隔离)
# ============================================================================
def _spawn_worker(worker_kind: str, mode: str, args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1" if mode == "vanilla_bi" else "0"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        worker_kind,
        "--_worker-mode",
        mode,
        "--model",
        args.model,
        "--gpu-mem-util",
        str(args.gpu_mem_util),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--decode-tokens",
        str(args.decode_tokens),
        "--steady-iters",
        str(args.steady_iters),
    ]
    if args.smoke:
        cmd.append("--smoke")
    if not args.flush_l2:
        cmd.append("--no-flush-l2")
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if args.hf_home:
        cmd.extend(["--hf-home", args.hf_home])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Worker {worker_kind} mode={mode} failed ({proc.returncode})")

    out = proc.stdout
    b_tag, e_tag = "=== W8_WORKER_JSON_BEGIN ===", "=== W8_WORKER_JSON_END ==="
    assert b_tag in out and e_tag in out, f"Missing worker JSON markers:\n{out[-1500:]}"
    payload = out.split(b_tag, 1)[1].split(e_tag, 1)[0].strip()
    return json.loads(payload)


def _interleaved_schedule(modes: list[str], rounds: int) -> list[tuple[int, str]]:
    sched = []
    for r in range(rounds):
        seq = modes if r % 2 == 0 else list(reversed(modes))
        for m in seq:
            sched.append((r, m))
    return sched


def main() -> None:
    parser = argparse.ArgumentParser(description="W8 3-Tier 4-Way Inference Benchmark")
    parser.add_argument(
        "--suite",
        default="l1,l2,profile",
        help="Comma-separated: l1,l2,profile,l3 or 'all'",
    )
    parser.add_argument(
        "--modes",
        default="vanilla,vanilla_bi,fast,full",
        help="Comma-separated subset of vanilla,vanilla_bi,fast,full",
    )
    parser.add_argument("--rounds", type=int, default=1, help="Interleaved rounds (>=2 for A->D->D->A)")
    parser.add_argument("--smoke", action="store_true", help="Small-VRAM smoke test (< 500 MiB)")
    parser.add_argument("--no-flush-l2", dest="flush_l2", action="store_false")
    parser.set_defaults(flush_l2=True)
    parser.add_argument("--tag", default="w8-v0-baseline")
    parser.add_argument("--save-snapshot", action="store_true")
    parser.add_argument("--out-json", default="")
    # L3 args
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--hf-home", default="")
    parser.add_argument("--enforce-eager", action="store_true", default=False)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--steady-iters", type=int, default=3)
    # Internal worker dispatch
    parser.add_argument("--_worker", default="")
    parser.add_argument("--_worker-mode", default="")
    args = parser.parse_args()

    _configure_hf_env(args.hf_home or None)

    if args._worker:
        if args._worker == "l2":
            res = _worker_l2_single_mode(args._worker_mode, args.smoke, args.flush_l2)
        elif args._worker == "profile":
            res = _worker_profile_single_mode(args._worker_mode, args.smoke)
        elif args._worker == "l3":
            res = _worker_l3_single_mode(
                args._worker_mode,
                args.model,
                args.enforce_eager,
                args.gpu_mem_util,
                args.max_model_len,
                args.max_num_batched_tokens,
                args.decode_tokens,
                args.steady_iters,
            )
        else:
            raise ValueError(f"Unknown worker: {args._worker}")
        print("=== W8_WORKER_JSON_BEGIN ===")
        print(json.dumps(res, ensure_ascii=False))
        print("=== W8_WORKER_JSON_END ===")
        return

    suites = (
        {"l1", "l2", "profile", "l3"}
        if args.suite.strip() == "all"
        else {s.strip() for s in args.suite.split(",") if s.strip()}
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        assert m in ALL_MODES, f"Unsupported mode {m}, expected one of {ALL_MODES}"

    report: dict = {
        "meta": collect_env_and_version_meta(args.tag, args.save_snapshot),
        "config": {
            "suites": sorted(suites),
            "modes": modes,
            "rounds": args.rounds,
            "smoke": args.smoke,
            "flush_l2": args.flush_l2,
        },
    }
    print(
        f"=== W8 Benchmark [{report['meta']['tag']}] on {report['meta']['gpu_name']} "
        f"(commit={report['meta']['git_commit'][:7]}, flush_l2={args.flush_l2}) ==="
    )

    if "l1" in suites:
        print("\n--- Running Suite L1 (Isolated Operators) ---")
        report["l1"] = run_l1_benchmark(args.smoke, args.flush_l2)

    if "l2" in suites:
        print(f"\n--- Running Suite L2 (Single MoE Layer, rounds={args.rounds}) ---")
        l2_runs = []
        for r, m in _interleaved_schedule(modes, args.rounds):
            print(f"  [L2 round={r} mode={m}] ...", flush=True)
            res = _spawn_worker("l2", m, args)
            res["round"] = r
            l2_runs.append(res)
            bi_str = ", ".join(
                f"{k}:eq={v['bitwise_equal']}(diff={v['max_abs_diff']:.2e})"
                for k, v in res["batch_invariance"].items()
            )
            lat_str = " | ".join(
                f"T={row['T']}:eager={row['eager_median_us']:.0f}us"
                + (
                    f"/cg={row['cudagraph_median_us']:.0f}us"
                    if row["cudagraph_median_us"] is not None
                    else ""
                )
                for row in res["latencies"]
            )
            print(f"    BI=[{bi_str}]")
            print(f"    {lat_str}")
        report["l2_runs"] = l2_runs

    if "profile" in suites:
        print("\n--- Running Suite Profile (Kernel Count & GPU Time Share) ---")
        prof_map = {}
        for m in modes:
            print(f"  [Profile mode={m}] ...", flush=True)
            res = _spawn_worker("profile", m, args)
            prof_map[m] = res
            for pr in res["profiles"]:
                top3 = ", ".join(
                    f"{k['name'][:28]}({k['device_us_per_iter']:.0f}us×{k['calls_per_iter']:g})"
                    for k in pr["top_kernels"][:3]
                )
                print(
                    f"    T={pr['T']:4d}: kernels={pr['cuda_kernel_calls_per_layer']:g} "
                    f"memsets={pr['memset_calls_per_layer']:g} d2h={pr['d2h_total']} h2d={pr['h2d_total']} "
                    f"dev_us={pr['total_device_us_per_layer']:.1f} | top3: {top3}"
                )
        report["profile"] = prof_map

    if "l3" in suites:
        print(f"\n--- Running Suite L3 (7B OLMoE End-to-End, rounds={args.rounds}) ---")
        l3_runs = []
        for r, m in _interleaved_schedule(modes, args.rounds):
            print(f"  [L3 round={r} mode={m}] ...", flush=True)
            res = _spawn_worker("l3", m, args)
            res["round"] = r
            l3_runs.append(res)
            print(
                f"    load={res['load_and_capture_s']}s warmup={res['jit_warmup_s']}s | "
                f"B1={res['decode_b1']['tok_per_s']} tok/s (TPOT~{res['decode_b1']['approx_tpot_ms']}ms) | "
                f"B8={res['decode_b8']['tok_per_s']} tok/s | "
                f"Prefill={res['prefill_b4']['input_tok_per_s']} in_tok/s | "
                f"BI_drift(B1_vs_B8)={res['e2e_batch_invariance_probe']['abs_logprob_drift_B1_vs_B8']:.3e}"
            )
        report["l3_runs"] = l3_runs

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()

