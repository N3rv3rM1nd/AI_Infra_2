import asyncio
import json
from datetime import datetime
from pathlib import Path

from bench.gpu import gpu_total_mib, gpu_used_mib, list_gpus, pick_gpu
from bench.service import VLLMService, ServiceConfig
from scripts.serve_olmoe import run_completion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FREE_MIB = 24_000

async def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_dir = PROJECT_ROOT / "logs" / "moe_trace" / run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    service_log = PROJECT_ROOT / "logs" / f"olmoe_trace_{run_id}.log"

    chosen = pick_gpu(required_free_mib=REQUIRED_FREE_MIB)

    # pick_gpu 的 used/free 是快照；启动前重新读一次，避免别人刚占卡。
    free_now_mib = gpu_total_mib(chosen.index) - gpu_used_mib(chosen.index)
    if free_now_mib < REQUIRED_FREE_MIB:
        raise RuntimeError(
            f"GPU {chosen.index} became busy: free={free_now_mib} MiB, "
            f"required={REQUIRED_FREE_MIB} MiB; retry later"
        )

    # 预留 8 GiB 给其他进程，避免 vLLM 申请过多导致启动失败。
    safe_util = int(
        min(0.85, max(0.35, (free_now_mib - 8192) / chosen.total_mib)) * 100
    ) / 100

    print("gpu:", chosen.index, chosen.name)
    print("free_mib_now:", free_now_mib, "util:", chosen.utilization)
    print("gpu_memory_utilization:", safe_util)
    print("trace_dir:", trace_dir)

    baseline_mib = gpu_used_mib(chosen.index)

    config = ServiceConfig(
        model="allenai/OLMoE-1B-7B-0924",
        port=8017,
        gpu_memory_utilization=safe_util,
        max_model_len=1024,
        cuda_visible_devices=str(chosen.index),
        log_path=service_log,
        ready_timeout_s=600.0,
        env={
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_HOME": "/data/hejiarui/.cache/huggingface",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_PLUGINS": "moe_trace",
            "MOE_TRACE_OUT_DIR": str(trace_dir),
        },
    )

    async with VLLMService(config) as service:
        loaded_mib = gpu_used_mib(chosen.index)
        result = await run_completion(config.port, config.model)
        print("request:", result["text"][:80])
        print("ttft_ms:", result["ttft_s"] * 1000 if result["ttft_s"] else None)
        print("total_ms:", result["total_s"] * 1000)

    trace_files = sorted(trace_dir.glob("trace_*.json"))
    print("trace files:", [p.name for p in trace_files])

    counts: dict[str, int] = {}
    processes = []
    errors = []

    for path in trace_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        processes.append(
            {
                "pid": data.get("pid"),
                "ppid": data.get("ppid"),
                "counts": data.get("counts", {}),
            }
        )
        for key, value in data.get("counts", {}).items():
            counts[key] = counts.get(key, 0) + value
        errors.extend(data.get("errors", []))

    log_text = service_log.read_text(encoding="utf-8", errors="replace")
    backend_lines = [
        line
        for line in log_text.splitlines()
        if "Using TRITON" in line
        or "Using MoEPrepareAndFinalize" in line
        or "Using TritonExperts" in line
    ]

    path_found = any(
        counts.get(key, 0) > 0
        for key in (
            "no_dp_ep.prepare",
            "no_dp_ep.finalize",
            "triton_moe.TritonExperts.apply",
            "olmoe.OlmoeMoE.forward",
        )
    )

    record = {
        "run_id": run_id,
        "gpu": chosen.index,
        "baseline_mib": baseline_mib,
        "loaded_mib": loaded_mib,
        "request": result,
        "trace_dir": str(trace_dir),
        "trace_files": [str(p) for p in trace_files],
        "processes": processes,
        "counts": counts,
        "errors": errors,
        "backend_lines": backend_lines,
        "path_found": path_found,
    }

    out = PROJECT_ROOT / "logs" / f"moe_trace_{run_id}.json"
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nbackend lines:")
    for line in backend_lines:
        print(" ", line)

    print("\ncounts:")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")

    print("\nerrors:")
    for err in errors:
        print(" ", err)

    print("\npath_found:", path_found)
    print("wrote:", out)


if __name__ == "__main__":
    asyncio.run(main())