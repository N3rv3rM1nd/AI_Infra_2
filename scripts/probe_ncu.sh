#!/usr/bin/env bash
# 开卡后的第一件事: 探测 profile 权限. 不测性能, 60 秒内跑完.
# 用法: bash scripts/probe_ncu.sh
# 末尾输出一行 VERDICT, 决定任务书走 §4 全流程还是分支 B.
set -uo pipefail

# 优先用仓库自带的 venv(有 torch), 否则退到系统 python3
if [[ -x ./.venv/bin/python ]]; then
  PY=./.venv/bin/python
else
  PY=python3
fi
PKG=$(ls -d .venv/lib/python*/site-packages 2>/dev/null | head -1)

ok=0
fail=0
note() { printf '  %-30s %s\n' "$1" "$2"; }

echo "== 0. 身份 =="
uhost=$(hostname)
echo "  host=$uhost uid=$(id -u)"
[[ "$(id -u)" == "0" ]] && { echo "  root=yes"; ok=$((ok+1)); } || echo "  root=no"

echo "== 1. GPU 状态(独占自检) =="
nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,clocks.sm \
  --format=csv,noheader 2>/dev/null || note "nvidia-smi" "MISSING"

echo "== 2. 驱动级 profile 开关 =="
PARAMS=/proc/driver/nvidia/params
if [[ -r $PARAMS ]] && grep -q RmProfilingAdminOnly "$PARAMS"; then
  v=$(grep RmProfilingAdminOnly "$PARAMS" | head -1 | tr -d ' ')
  echo "  $v"
  [[ "$v" == *"=0"* ]] && echo "  -> 非 root 也可 profile" \
                       || echo "  -> 需要 root 或 CAP_SYS_ADMIN"
else
  note "读 $PARAMS" "不可读(容器常见)"
fi

echo "== 3. ncu =="
if command -v ncu >/dev/null 2>&1; then
  ncu --version 2>&1 | sed -n '4p' | sed 's/^/  /'
  ok=$((ok+1))
else
  note "ncu" "MISSING —— 需装 Nsight Compute"; fail=$((fail+1))
fi

echo "== 4. 反汇编工具 =="
if [[ -n "${PKG:-}" && -x "$PKG/triton/backends/nvidia/bin/cuobjdump" ]]; then
  note "cuobjdump" "$PKG/triton/backends/nvidia/bin/cuobjdump"
elif command -v cuobjdump >/dev/null 2>&1; then
  note "cuobjdump" "$(command -v cuobjdump)"
else
  note "cuobjdump" "MISSING(只影响画像)"
fi

echo "== 5. 真采一次(才算验证权限) =="
collect_ok=0
if command -v ncu >/dev/null 2>&1; then
  cat > /tmp/_ncu_probe.py <<'PYEOF'
import torch
a = torch.ones(1 << 20, device="cuda")
b = torch.empty_like(a)
b.copy_(a)
torch.cuda.synchronize()
print("torch kernel ok")
PYEOF
  out=$(ncu --launch-count 1 --metrics dram__bytes_read.sum \
        --target-processes all "$PY" /tmp/_ncu_probe.py 2>&1)
  rc=$?
  if [[ $rc -eq 0 ]] && grep -q "dram__bytes_read" <<<"$out"; then
    echo "  -> 采集成功"; ok=$((ok+1)); collect_ok=1
    grep -i "dram__bytes_read" <<<"$out" | head -1 | sed 's/^/     /'
    grep -c 'Profiling' <<<"$out" | sed 's/^/     profiled_launches=/'
  else
    echo "  -> 采集失败(rc=$rc), 首 10 行:"
    sed -n '1,10p' <<<"$out" | sed 's/^/     /'
    fail=$((fail+1))
  fi
else
  note "跳过分片 5" "没有 ncu"
fi

echo "== 6. 盘与缓存 =="
df -h . | tail -1 | sed 's/^/  /'
note "TRITON_CACHE_DIR" "${TRITON_CACHE_DIR:-<未设置>}"

echo
if [[ $collect_ok -eq 1 ]]; then
  echo "VERDICT: NCU_OK —— 走任务书 §4 全流程"
else
  echo "VERDICT: NCU_UNAVAILABLE —— 只做 A/B, 任务书分支 B"
fi
exit 0
