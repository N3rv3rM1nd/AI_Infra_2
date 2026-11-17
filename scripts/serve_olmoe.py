import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from bench.gpu import (
    PeakMemorySampler,
    build_attribution,
    format_gpu_table,
    gpu_used_mib,
    gpus_by_pgid,
    list_gpus,
    pick_gpu,
    process_group_memory_mib,
)
from bench.service import ServiceConfig, VLLMService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FREE_MIB = 24_000


async def run_completion(port: int, model: str) -> dict:
    prompt = "The capital of France is"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
    }
    url = f"http://127.0.0.1:{port}/v1/completions"

    start = time.perf_counter()
    ttft_s: float | None = None
    text_parts: list[str] = []
    n_chunks = 0

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0)
    ) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break

                chunk = json.loads(data)
                for choice in chunk.get("choices") or []:
                    text = choice.get("text") or ""
                    if not text:
                        continue
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - start
                    text_parts.append(text)
                    n_chunks += 1

    total_s = time.perf_counter() - start
    return {
        "prompt": prompt,
        "max_tokens": 16,
        "ttft_s": ttft_s,
        "total_s": total_s,
        "text": "".join(text_parts),
        "n_text_chunks": n_chunks,
    }


async def main() -> None:
    gpus = list_gpus()
    print(format_gpu_table(gpus))

    chosen = pick_gpu(required_free_mib=REQUIRED_FREE_MIB)
    safe_util = int(
        min(
            0.85,
            max(0.35, (chosen.free_mib - 4096) / chosen.total_mib),
        )
        * 100
    ) / 100
    print(
        f"\npick: gpu={chosen.index} {chosen.name} "
        f"free={chosen.free_mib} MiB util={chosen.utilization}% "
        f"gpu_memory_utilization={safe_util}"
    )

    baseline_mib = gpu_used_mib(chosen.index)
    print("baseline:", baseline_mib, "MiB")

    config = ServiceConfig(
        model="allenai/OLMoE-1B-7B-0924",
        port=8016,
        gpu_memory_utilization=safe_util,
        max_model_len=2048,
        cuda_visible_devices=str(chosen.index),
        log_path=PROJECT_ROOT / "logs" / "olmoe_smoke.log",
        env={
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_HOME": "/data/hejiarui/.cache/huggingface",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        },
    )

    async with VLLMService(config) as service:
        loaded_mib = gpu_used_mib(chosen.index)
        pgid = service.pgid
        our_mem = process_group_memory_mib(pgid) if pgid is not None else {}

        async with PeakMemorySampler(chosen.index) as sampler:
            request_result = await run_completion(config.port, config.model)
            await asyncio.sleep(0.5)

        attribution = build_attribution(
            gpu_index=chosen.index,
            baseline_mib=baseline_mib,
            loaded_mib=loaded_mib,
            peak_mib=sampler.peak_mib,
            our_proc_mib=sum(our_mem.values()),
        )

        print("ready:", service.model_info)
        print("pid:", service.pid, "pgid:", service.pgid)
        print("gpus by pgid:", gpus_by_pgid(pgid) if pgid is not None else [])
        print("ours:", our_mem)
        print("attribution:", attribution)
        print(
            "completion:",
            repr(request_result["text"][:80]),
            "ttft_ms=",
            (
                round(request_result["ttft_s"] * 1000, 1)
                if request_result["ttft_s"] is not None
                else None
            ),
            "total_ms=",
            round(request_result["total_s"] * 1000, 1),
            "chunks=",
            request_result["n_text_chunks"],
        )

        record = {
            "request": request_result,
            "gpu": asdict(chosen),
            "gpu_memory_utilization": safe_util,
            "baseline_mib": baseline_mib,
            "loaded_mib": loaded_mib,
            "peak_mib": sampler.peak_mib,
            "our_mem": our_mem,
            "gpus_by_pgid": gpus_by_pgid(pgid) if pgid is not None else [],
            "model_info": service.model_info,
            "pid": service.pid,
            "pgid": service.pgid,
            "attribution": asdict(attribution),
        }
        out = PROJECT_ROOT / "logs" / "olmoe_smoke_gpu.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("wrote:", out)

    await asyncio.sleep(1.0)
    after_mib = gpu_used_mib(chosen.index)
    print("after stop:", after_mib, "MiB; baseline:", baseline_mib, "MiB")


if __name__ == "__main__":
    asyncio.run(main())
