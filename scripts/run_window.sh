#!/usr/bin/env bash
# 任务书 §4 的完整执行: 探测 -> 干跑 -> A/B(prefill+decode) -> ncu -> 汇总
# 用法: bash scripts/run_window.sh [GPU_INDEX]
set -uo pipefail

GPU="${1:-0}"
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="$GPU"
export TRITON_CACHE_DIR="$HOME/triton_cache"
export PATH="$PWD/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin:$PATH"
mkdir -p logs "$TRITON_CACHE_DIR"

PY=./.venv/bin/python
STAMP=$(date +%m%d_%H%M)

echo "########## 0. 环境与独占自检 ##########"
"$PY" - <<'PYEOF'
import torch
p = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "| triton", __import__("triton").__version__)
print("device", p.name, "| sm", p.multi_processor_count,
      "| L2_MB", round(p.L2_cache_size / 2**20, 1),
      "| mem_GB", round(p.total_memory / 2**30, 1))
PYEOF
nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,clocks.sm \
    --format=csv,noheader

echo
echo "########## 1. probe_ncu ##########"
bash scripts/probe_ncu.sh | tail -14

echo
echo "########## 2. 干跑(位级断言) ##########"
QUICK=1 "$PY" scripts/bench_combine.py || { echo "[FATAL] prefill 干跑失败"; exit 1; }
QUICK=1 "$PY" scripts/bench_combine.py --shape decode || { echo "[FATAL] decode 干跑失败"; exit 1; }

echo
echo "########## 3. A/B prefill (7 轮, 信封) ##########"
AB=logs/snap_ab_${STAMP}
bash scripts/snapshot.sh "$AB" -- env BENCH=1 ROUNDS=7 "$PY" \
    scripts/bench_combine.py --csv "$AB/samples.csv"
echo "--- $AB/stdout.log 尾部 ---"
tail -22 "$AB/stdout.log"

echo
echo "########## 4. decode 记录(3 轮, 不作验收) ##########"
BD=logs/snap_decode_${STAMP}
bash scripts/snapshot.sh "$BD" -- env BENCH=1 ROUNDS=3 "$PY" \
    scripts/bench_combine.py --shape decode --csv "$BD/samples.csv"
tail -12 "$BD/stdout.log"

echo
echo "########## 5. ncu: v1 ##########"
SKIP1=$("$PY" scripts/profile_combine.py --variant v1 --bt 16 --bh 128 --w 8 \
    --warmup 3 --iters 1 | tee /tmp/pf_v1.txt | sed -n 's/^launch_skip=\([0-9]*\).*/\1/p')
echo "launch_skip=$SKIP1"
N1=logs/ncu_v1_${STAMP}.txt
ncu --launch-skip "${SKIP1:-5}" --launch-count 1 \
    --kernel-name regex:kernel_combine_tokens \
    --clock-control base --cache-control all \
    --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,\
dram__bytes_read.sum,dram__bytes_write.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,\
smsp__warps_eligible.avg.per_cycle_active,\
smsp__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,launch__occupancy_limit_registers,\
launch__waves_per_multiprocessor \
    "$PY" scripts/profile_combine.py --variant v1 --bt 16 --bh 128 --w 8 \
    --warmup 3 --iters 1 > "$N1" 2>&1
grep -c 'Profiling' "$N1" | sed 's/^/profiled_launches=/'
tail -24 "$N1"

echo
echo "########## 6. ncu: v2 ##########"
SKIP2=$("$PY" scripts/profile_combine.py --variant v2 --bt 16 --bh 128 --w 8 \
    --warmup 3 --iters 1 | tee /tmp/pf_v2.txt | sed -n 's/^launch_skip=\([0-9]*\).*/\1/p')
echo "launch_skip=$SKIP2"
N2=logs/ncu_v2_${STAMP}.txt
ncu --launch-skip "${SKIP2:-5}" --launch-count 1 \
    --kernel-name regex:kernel_combine_tokens \
    --clock-control base --cache-control all \
    --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,\
dram__bytes_read.sum,dram__bytes_write.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,\
smsp__warps_eligible.avg.per_cycle_active,\
smsp__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,launch__occupancy_limit_registers,\
launch__waves_per_multiprocessor \
    "$PY" scripts/profile_combine.py --variant v2 --bt 16 --bh 128 --w 8 \
    --warmup 3 --iters 1 > "$N2" 2>&1
grep -c 'Profiling' "$N2" | sed 's/^/profiled_launches=/'
tail -24 "$N2"

echo
echo "########## 7. 画像(4090 口径) ##########"
"$PY" scripts/inspect_kernel.py --out "logs/regs_4090_${STAMP}.csv" --sass \
    > "logs/regs_4090_${STAMP}.log" 2>&1
grep -e "dtypes" -e " 16 128  8" "logs/regs_4090_${STAMP}.log" | head -6

echo
echo "########## 完成 ##########"
echo "AB 信封:     $AB"
echo "decode 信封: $BD"
echo "ncu:         $N1  $N2"
echo "画像:        logs/regs_4090_${STAMP}.csv"
