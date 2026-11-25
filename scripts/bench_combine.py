"""
combine 的双模式脚本.

默认: 只验证跑通与数值, 不打印时间 (适配共享机).
BENCH=1: 计时, ABBA 交错 A/B + 同轮标尺; 只在独占窗口使用.

标尺 = 同尺寸的顺序 device copy, 用来归一化"当前可用带宽".
结论只报 "占标尺的百分比" 与 IQR, 绝对 us 不可跨天比较.
"""
import os
import statistics
import subprocess

import torch

from ops.triton.combine import combine_tokens, combine_tokens_v2
from ops.triton.pipeline import organize_tokens
from reference.combine_det import combine_gather, combine_oracle
from triton_cuda_test.triton_token_gather import do_bench

DEV = torch.device("cuda")
T, K, E, B, H = 8192, 8, 64, 64, 2048
DT = torch.bfloat16

# 窗口里的三个点: 现有最优点 + 唯一 smem=0 的组合
CFGS = [("v1", 16, 128, 8), ("v2", 16, 128, 8), ("v2", 32, 64, 8)]
FN = {"v1": combine_tokens, "v2": combine_tokens_v2}
ROUNDS = 5


def build():
    g = torch.Generator().manual_seed(0)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    eid = torch.stack(rows).to(DEV)
    X = torch.randn(T, H, generator=g).to(DT).to(DEV)
    gl, Xp = organize_tokens(eid, X, B, E)
    a = torch.rand(T, K, generator=g).to(DT).to(DEV)

    g2 = torch.Generator().manual_seed(1)
    z = torch.randn(T, K, H, generator=g2).to(DT).to(DEV)
    Zp = torch.zeros((gl.perm.numel(), H), dtype=DT, device=DEV)
    Zp[gl.pos.long()] = z
    return gl, Xp, a, z, Zp


def gpu_state():
    """打印占用情况: 争用窗口的数字不能进结论."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory,"
                             "memory.used,clocks.sm", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"[warn] 读不到 nvidia-smi: {e}"
    return out


def main():
    gl, Xp, a, z, Zp = build()
    tkp = int(gl.tk_pad.item())

    Y = combine_tokens(Zp, gl.pos, a)
    ref = combine_oracle(Zp, gl.pos, a)
    err = (Y.to(torch.float64) - ref).abs().max().item()

    g = combine_gather(Zp, gl.pos, a)
    same_bf16 = torch.equal(Y, g)

    print(f"T={T} K={K} E={E} B={B} H={H} {DT}")
    print(f"tk_pad={tkp} perm={gl.perm.numel()} Xp={tuple(Xp.shape)}")
    print(f"max|kernel-oracle| = {err:.3e}")
    print(f"位级相等：{same_bf16}")

    if os.environ.get("BENCH") != "1":
        print("functional only: 未计时")
        return

    print("\nGPU 状态(独占窗口应 <10%):")
    print(gpu_state())

    moved = (T * K * H + T * H) * 2          # combine: 读 TK 行 + 写 T 行
    ruler_out = torch.empty_like(Zp)
    ruler_bytes = 2 * Zp.numel() * 2         # 顺序 copy: 读 + 写

    def ruler():
        ruler_out.copy_(Zp)

    ok = {}
    for name, bt, bh, w in CFGS:
        ok[(name, bt, bh, w)] = torch.equal(
            FN[name](Zp, gl.pos, a, block_t=bt, block_h=bh, num_warps=w,
                     check_pos=False), Y)

    samples = {c: [] for c in CFGS}
    r_samples = []
    for r in range(ROUNDS):
        order = CFGS if r % 2 == 0 else CFGS[::-1]   # ABBA 抵消漂移
        for name, bt, bh, w in order:
            fn = lambda: FN[name](Zp, gl.pos, a, block_t=bt, block_h=bh,
                                  num_warps=w, check_pos=False)
            samples[(name, bt, bh, w)].append(do_bench(fn))
        r_samples.append(do_bench(ruler))

    r_med = statistics.median(r_samples)
    r_bw = ruler_bytes / (r_med * 1e-3) / 1e9
    print(f"\n标尺(顺序copy {ruler_bytes/2**20:.0f}MiB): "
          f"{r_med*1e3:.1f}us  {r_bw:.1f} GB/s  "
          f"IQR {(max(r_samples)-min(r_samples))*1e3:.1f}us")

    print(f"\n{'var':>4} {'bt':>3} {'bh':>4} {'w':>2} {'median_us':>10} "
          f"{'IQR_us':>7} {'GB/s':>7} {'%标尺':>7} {'位级':>6}")
    for c in CFGS:
        name, bt, bh, w = c
        xs = samples[c]
        med = statistics.median(xs)
        bw = moved / (med * 1e-3) / 1e9
        print(f"{name:>4} {bt:>3} {bh:>4} {w:>2} {med*1e3:>10.1f} "
              f"{(max(xs)-min(xs))*1e3:>7.1f} {bw:>7.1f} "
              f"{bw/r_bw*100:>6.1f}% {str(ok[c]):>6}")

    print("\n判据: IQR/median <= 5% 才算有效; '%标尺' 才是可跨天比较的数")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
