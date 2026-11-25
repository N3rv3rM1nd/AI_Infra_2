#!/usr/bin/env bash
# 开卡后的第一件事: 探测 profile 权限. 不测性能, 60 秒内跑完.
# 用法: bash scripts/probe_ncu.sh
# 输出末尾有一行 VERDICT, 直接决定任务书走分支 B(无 ncu) 还是正常流程.
set -uo pipefail

ok=0
fail=0
note() { printf '  %-46s %s\n' "$1" "$2"; }

echo "== 0. 身份 =="
if [[ "$(id -u)" == "0" ]]; then
  echo "  root=yes"; ok=$((ok+1))
else
  echo "  root=no (非 root 也可能可用, 取决于 cap 与驱动参数)"
fi

echo "== 1. GPU 是否闲置(独占自检) =="
nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,clocks.sm \
  --format=csv,noheader 2>/dev/null || note "nvidia-smi" "MISSING"

echo "== 2. 驱动级 profile 开关 =="
PARAMS=/proc/driver/nvidia/params
if [[ -r $PARAMS ]] && grep -q RmProfilingAdminOnly "$PARAMS"; then
  v=$(grep RmProfilingAdminOnly "$PARAMS" | head -1 | tr -d ' ')
  echo "  $v"
  if [[ "$v" == *"=0"* ]]; then
    echo "  -> 非 root 也可profile"; ok=$((ok+1))
  else
    echo "  -> 需要 root 或 CAP_SYS_ADMIN"
  fi
else
  note "读 $PARAMS" "不可读(容器内常见)"
fi

echo "== 3. ncu 是否安装 =="
if command -v ncu >/dev/null 2>&1; then
  ncu --version 2>&1 | head -2 | sed 's/^/  /'; ok=$((ok+1))
else
  note "ncu" "MISSING —— 需要装 Nsight Compute 或换机器"; fail=$((fail+1))
fi

echo "== 4. 反汇编工具(Triton 自带) =="
CB=$(ls .venv/lib/python*/site-packages/triton/backends/nvidia/bin/cuobjdump 2>/dev/null | head -1)
[[ -n "$CB" ]] && note "cuobjdump" "$CB" || note "cuobjdump" "MISSING(只影响画像, 不影响 profile)"

echo "== 5. 最小采集试验(真的采一次, 验证权限) =="
collect_ok=0
cat > /tmp/_ncu_probe.py <<'PY'
import torch
a = torch.ones(1 << 20, device="cuda")
b = torch.empty_like(a)
b.copy_(a)
torch.cuda.synchronize()
PY
if command -v ncu >/dev/null 2>&1; then
  out=$(ncu --launch-count 1 --metrics dram__bytes_read.sum \
        --target-processes all python /tmp/_ncu_probe.py 2>&1)
  rc=$?
  if [[ $rc -eq 0 ]] && grep -qi "dram__bytes_read" <<<"$out"; then
    echo "  -> 采集成功"; ok=$((ok+1)); collect_ok=1
    grep -i "dram__bytes_read" <<<"$out" | head -2 | sed 's/^/     /'
  else
    echo "  -> 采集失败(rc=$rc), 首 8 行:"
    sed -n '1,8p' <<<"$out" | sed 's/^/     /'
    fail=$((fail+1))
  fi
else
  note "跳过分片5" "没有 ncu"
fi

echo "== 6. 盘与本机缓存 =="
df -h . | tail -1 | sed 's/^/  /'
note "TRITON_CACHE_DIR" "${TRITON_CACHE_DIR:-<未设置>}"

echo
if [[ $collect_ok -eq 1 ]]; then
  echo "VERDICT: NCU_OK —— 走任务书 4.3 全流程(2h)"
else
  echo "VERDICT: NCU_UNAVAILABLE —— 只做 A/B, 1h 档, 任务书分支 B"
fi
exit 0
