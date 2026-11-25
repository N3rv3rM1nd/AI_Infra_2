#!/usr/bin/env bash
# 一次测量的"信封": 把代码状态、环境、命令、GPU 状态与原始输出封在一个目录里.
#
# 用法:
#   scripts/snapshot.sh logs/snap_xxx -- env BENCH=1 CUDA_VISIBLE_DEVICES=2 \
#       .venv/bin/python scripts/bench_combine.py
#
# 产出 (logs/snap_xxx/):
#   commit.txt         HEAD 与分支
#   status.txt         git status --porcelain
#   dirty.patch        相对 HEAD 的未提交改动 (空文件表示干净)
#   untracked.txt      未被 git 跟踪的文件
#   repo.bundle        全量仓库快照 (失败时写 repo.bundle.err)
#   env.txt            python/torch/triton/cuda/GPU 型号
#   gpu_before.csv     跑前 GPU 状态
#   gpu_after.csv      跑后 GPU 状态
#   cmd.txt            完整命令行
#   stdout.log         程序输出
#   run.txt            返回码与耗时
set -uo pipefail

if [[ $# -lt 3 || "$2" != "--" ]]; then
  echo "usage: $0 <outdir> -- <command...>" >&2
  exit 2
fi

OUT="$1"; shift 2
mkdir -p "$OUT"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

PY="${PYTHON:-.venv/bin/python}"

# --- 代码状态 ---
git rev-parse HEAD > "$OUT/commit.txt" 2>&1 || true
git rev-parse --abbrev-ref HEAD >> "$OUT/commit.txt" 2>&1 || true
git status --porcelain > "$OUT/status.txt" 2>&1 || true
git diff HEAD > "$OUT/dirty.patch" 2>&1 || true
git ls-files --others --exclude-standard > "$OUT/untracked.txt" 2>&1 || true
git bundle create "$OUT/repo.bundle" --all > /dev/null 2>&1 \
  || echo "git bundle failed" > "$OUT/repo.bundle.err"

# --- 环境 ---
{
  echo "host: $(hostname)"
  echo "date: $(date -Is)"
  "$PY" - <<'PY' 2>&1 || echo "python env probe failed"
import platform, sys
print("python:", sys.version.split()[0])
try:
    import torch
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)
    print("cuda_available:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"  gpu{i}:", torch.cuda.get_device_name(i))
except Exception as e:
    print("torch probe failed:", type(e).__name__, e)
try:
    import triton
    print("triton:", triton.__version__)
except Exception as e:
    print("triton probe failed:", type(e).__name__, e)
PY
} > "$OUT/env.txt" 2>&1

GPU_Q="index,name,driver_version,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"
nvidia-smi --query-gpu="$GPU_Q" --format=csv > "$OUT/gpu_before.csv" 2>&1 || true

# --- 命令与执行 ---
printf '%s\n' "$*" > "$OUT/cmd.txt"
echo "[snapshot] out=$OUT"
echo "[snapshot] cmd=$*"

START=$(date +%s)
"$@" 2>&1 | tee "$OUT/stdout.log"
RC=${PIPESTATUS[0]}
END=$(date +%s)

nvidia-smi --query-gpu="$GPU_Q" --format=csv > "$OUT/gpu_after.csv" 2>&1 || true
{
  echo "return_code: $RC"
  echo "duration_s: $((END - START))"
} > "$OUT/run.txt"

echo "[snapshot] rc=$RC duration=$((END - START))s -> $OUT"
exit "$RC"
