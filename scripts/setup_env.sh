#!/usr/bin/env bash
# 从零重建一台"能跑 combine A/B + ncu profile"的机器.
# 实测环境: Ubuntu 24.04 + RTX 4090 + driver 580.173.02 (2026-11-25).
#
# 用法: 在仓库根目录  bash scripts/setup_env.sh [triton_version]
#   triton 版本必须与实验机一致(默认 3.7.1), 否则 kernel 的 codegen 不可比.
#
# 为什么不用 `pip install triton`: 实测 PyPI 直连会卡在 2.4MB/s 甚至 0 字节,
# 且容易拿到 aarch64 轮子(装完 libtriton.so 架构不对). 这里按元数据校验
# 架构与大小, 再从镜像 curl 下载.
set -uo pipefail

TRITON_VER="${1:-3.7.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
MIRROR="${MIRROR:-https://pypi.tuna.tsinghua.edu.cn}"

cd "$(dirname "$0")/.." || exit 1
echo "repo=$PWD  triton=$TRITON_VER"

# ---------- 1. 系统依赖 + ncu ----------
# 坑: unattended-upgrades 会长期占 dpkg 锁, 导致 apt 静默失败(ensurepip 缺失)
systemctl stop unattended-upgrades 2>/dev/null || true
systemctl stop apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
for _ in $(seq 1 60); do
    fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || break
    sleep 5
done
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y python3.12-venv python3-pip nsight-compute

# ---------- 2. venv + torch ----------
python3 -m venv .venv
V="$PWD/.venv/bin"
"$V/pip" install -q --upgrade pip
"$V/pip" install --index-url "$TORCH_INDEX" torch
"$V/pip" install -q pytest numpy

# ---------- 3. triton: 精确版本 + 架构/大小校验 ----------
PYVER=$("$V/python" -c 'import sys;print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')
curl -s --max-time 60 "https://pypi.org/pypi/triton/${TRITON_VER}/json" -o /tmp/tj.json
read -r TSIZE TFN TURL < <("$V/python" - /tmp/tj.json "$PYVER" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
py = sys.argv[2]
cand = [u for u in d["urls"]
        if u["filename"].endswith(".whl")
        and py in u["filename"]
        and "x86_64" in u["filename"]
        and "aarch64" not in u["filename"]]
assert cand, f"PyPI 上没有 {py} x86_64 的 triton 轮子"
c = cand[0]
print(c["size"], c["filename"], c["url"])
PY
)
echo "triton 轮子: $TFN ($TSIZE B)"
WHL="/tmp/$TFN"
MURL=$(echo "$TURL" | sed "s#https://files.pythonhosted.org#$MIRROR#")
for U in "$MURL" "$TURL"; do
    for _ in 1 2 3 4 5; do
        cur=$(stat -c%s "$WHL" 2>/dev/null || echo 0)
        [[ "$cur" == "$TSIZE" ]] && break 2
        curl -L --retry 3 -C - --max-time 900 -o "$WHL" "$U" || true
    done
done
[[ "$(stat -c%s "$WHL")" == "$TSIZE" ]] || { echo "[FATAL] triton 轮子不完整"; exit 1; }
"$V/pip" install --force-reinstall --no-deps "$WHL"

# ---------- 4. 验账 ----------
"$V/python" - <<'PY'
import torch, triton
p = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "| triton", triton.__version__)
print("has_gather", hasattr(triton.language, "gather"))
print("device", p.name, "sm", p.multi_processor_count, "L2_MB", p.L2_cache_size / 2**20)
PY
command -v ncu >/dev/null && ncu --version 2>&1 | sed -n '4p'
echo "[done] 接着跑: bash scripts/probe_ncu.sh  然后  bash scripts/run_window.sh"
