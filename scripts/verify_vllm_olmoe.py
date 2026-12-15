"""W7 端到端真实模型验证脚本：在 allenai/OLMoE-1B-7B-0924 上三路对照 (vanilla / fast / full).

验证项:
  1. 调用计数硬证据: patched_count == 16, call_count / prefill_calls / decode_calls (0 死分支)
  2. 同 prompt 贪心解码 (temperature=0) 文本一致率、token 一致率与 top-1 logprob 最大绝对差
  3. 支持 --enforce-eager / --no-enforce-eager 分别验收 eager 精确计数与 torch.compile/CUDA Graph 兼容性

用法:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --all
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --mode full --no-enforce-eager
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# 必须在导入 vllm 前设置单进程与离线缓存，保证进程内挂载和精确统计
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HF_HOME", "/data/hejiarui/.cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROMPTS = [
    "The capital of France is",
    "In Python, a function to compute Fibonacci numbers is:\ndef fib(n):\n",
    "Mixture of Experts (MoE) models improve efficiency by",
]


def run_single_mode(
    mode: str,
    model_name: str,
    enforce_eager: bool,
    max_tokens: int,
    gpu_mem_util: float,
    max_model_len: int,
) -> dict:
    import torch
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

    t0 = time.perf_counter()
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        max_num_seqs=8,
        disable_log_stats=True,
    )
    load_s = time.perf_counter() - t0

    # 清零 warmup 期间的计数，只统计本次正式 generate 的真实执行次数
    stats_after_load = get_adapter_stats()
    patched_count = stats_after_load["patched_count"]
    reset_adapter_stats()
    # 恢复 mode 与 patched_count 记录（仅清 call_count / prefill / decode）
    if mode in ("fast", "full"):
        install_adapter(mode=mode)

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=5)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    outputs = llm.generate(PROMPTS, sp, use_tqdm=False)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t1

    stats = get_adapter_stats()
    stats["patched_count"] = patched_count

    records = []
    for p, out in zip(PROMPTS, outputs):
        comp = out.outputs[0]
        top1_lps = []
        if comp.logprobs:
            for tid, lp_dict in zip(comp.token_ids, comp.logprobs):
                entry = lp_dict.get(tid)
                top1_lps.append(float(entry.logprob) if entry is not None else float("nan"))
        records.append({
            "prompt": p,
            "text": comp.text,
            "token_ids": list(comp.token_ids),
            "top1_logprobs": top1_lps,
        })

    uninstall_adapter()
    return {
        "mode": mode,
        "model": model_name,
        "enforce_eager": enforce_eager,
        "load_s": round(load_s, 2),
        "gen_s_informal": round(gen_s, 4),
        "stats_after_load": stats_after_load,
        "stats_generate": stats,
        "records": records,
    }


def compare_against_vanilla(ref: dict, cand: dict) -> dict:
    exact_text_matches = 0
    total_tokens = 0
    matched_tokens = 0
    first_step_lp_diffs = []
    all_matched_lp_diffs = []

    for r_ref, r_got in zip(ref["records"], cand["records"]):
        if r_ref["text"] == r_got["text"]:
            exact_text_matches += 1
        t_ref = r_ref["token_ids"]
        t_got = r_got["token_ids"]
        lp_ref = r_ref["top1_logprobs"]
        lp_got = r_got["top1_logprobs"]
        n = min(len(t_ref), len(t_got))
        total_tokens += max(len(t_ref), len(t_got))
        for i in range(n):
            if t_ref[i] == t_got[i]:
                matched_tokens += 1
                diff = abs(lp_ref[i] - lp_got[i])
                all_matched_lp_diffs.append(diff)
                if i == 0:
                    first_step_lp_diffs.append(diff)

    return {
        "mode": cand["mode"],
        "exact_text_match": f"{exact_text_matches}/{len(ref['records'])}",
        "token_match": f"{matched_tokens}/{total_tokens}",
        "max_first_step_logprob_diff": max(first_step_lp_diffs) if first_step_lp_diffs else float("nan"),
        "max_matched_logprob_diff": max(all_matched_lp_diffs) if all_matched_lp_diffs else float("nan"),
        "patched_count": cand["stats_generate"]["patched_count"],
        "call_count": cand["stats_generate"]["call_count"],
        "prefill_calls": cand["stats_generate"]["prefill_calls"],
        "decode_calls": cand["stats_generate"]["decode_calls"],
        "gen_s_informal": cand["gen_s_informal"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vanilla", "fast", "full"], default="vanilla")
    p.add_argument("--all", action="store_true", help="子进程隔离依次跑 vanilla / fast / full 并汇总对账")
    p.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--gpu-mem-util", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=512)
    p.add_argument("--no-enforce-eager", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    enforce_eager = not args.no_enforce_eager

    if not args.all:
        res = run_single_mode(
            args.mode, args.model, enforce_eager,
            args.max_tokens, args.gpu_mem_util, args.max_model_len,
        )
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== RESULT_JSON_BEGIN ===")
        print(json.dumps(res, ensure_ascii=False))
        print(f"=== RESULT_JSON_END ===")
        return

    results = {}
    for m in ("vanilla", "fast", "full"):
        print(f"\n>>> Running mode={m} (enforce_eager={enforce_eager}) ...", flush=True)
        cmd = [
            sys.executable, __file__,
            "--mode", m,
            "--model", args.model,
            "--max-tokens", str(args.max_tokens),
            "--gpu-mem-util", str(args.gpu_mem_util),
            "--max-model-len", str(args.max_model_len),
        ]
        if args.no_enforce_eager:
            cmd.append("--no-enforce-eager")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[ERROR] mode={m} failed (rc={proc.returncode})")
            print(proc.stdout[-2000:])
            print(proc.stderr[-3000:])
            sys.exit(proc.returncode)
        marker_a = "=== RESULT_JSON_BEGIN ==="
        marker_b = "=== RESULT_JSON_END ==="
        s = proc.stdout
        raw = s[s.index(marker_a) + len(marker_a) : s.index(marker_b)].strip()
        results[m] = json.loads(raw)
        st = results[m]["stats_generate"]
        print(
            f"[DONE] mode={m} | load={results[m]['load_s']}s | gen(informal)={results[m]['gen_s_informal']}s | "
            f"patched={st['patched_count']} | calls={st['call_count']} (prefill={st['prefill_calls']}, decode={st['decode_calls']})",
            flush=True,
        )

    print("\n================ W7 3-WAY SUMMARY (OLMoE-1B-7B) ================")
    for m in ("fast", "full"):
        cmp = compare_against_vanilla(results["vanilla"], results[m])
        print(json.dumps(cmp, indent=2, ensure_ascii=False))

    print("\n--- Sample Outputs (Prompt 0) ---")
    for m in ("vanilla", "fast", "full"):
        print(f"[{m}] {results[m]['records'][0]['text']!r}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

