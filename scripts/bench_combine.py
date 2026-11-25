"""
combine 的测量入口.

用法:
  QUICK=1 python scripts/bench_combine.py          # 干跑: 验证能跑通 + 位级相等, 不计时
  BENCH=1 python scripts/bench_combine.py          # 计时: 配对 A/B + 探索点 + 同轮标尺
  python scripts/bench_combine.py --shape decode   # 小 T 形状(仅记录, 不作验收)

口径声明(写结论时必须一并给出):
  - kernel-only: 复用预分配 Y; api: Y=None, 走 PyTorch 缓存分配器. 两个数都报.
  - do_bench: warmup 10 + rep 100 连跑逐次取均值, **不 flush L2**, 无逐次样本.
    因此 pos/a (131~262 KB) 常驻 L2, 其成本只剩发射开销.
  - 每轮 = 一个样本; 分位数用线性插值(见 quantile); n 小, 不作显著性宣称.
"""
import argparse
import os
import statistics
import subprocess
import sys

import torch

from ops.triton.combine import combine_tokens, combine_tokens_v2
from ops.triton.pipeline import organize_tokens
from reference.combine_det import combine_gather, combine_oracle
from triton_cuda_test.triton_token_gather import do_bench

DEV = torch.device("cuda")
K, E, B, H = 8, 64, 64, 2048
DT = torch.bfloat16                   # 专家输出
AT = torch.float32                    # 路由权重: 与 vLLM router 一致, 也是 inspect_kernel 的口径

PAIR = [("v1", 16, 128, 8), ("v2", 16, 128, 8)]      # 主对照: 严格 A/B
EXPLORE = [("v2", 32, 64, 8)]                        # 探索点: smem=0 的降级路径
FN = {"v1": combine_tokens, "v2": combine_tokens_v2}
ROUNDS = int(os.environ.get("ROUNDS", "7"))


def build(T):
    g = torch.Generator().manual_seed(0)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    eid = torch.stack(rows).to(DEV)
    X = torch.randn(T, H, generator=g).to(DT).to(DEV)
    gl, Xp = organize_tokens(eid, X, B, E)
    a = torch.rand(T, K, generator=g).to(AT).to(DEV)     # fp32 权重
    g2 = torch.Generator().manual_seed(1)
    z = torch.randn(T, K, H, generator=g2).to(DT).to(DEV)
    Zp = torch.zeros((gl.perm.numel(), H), dtype=DT, device=DEV)
    Zp[gl.pos.long()] = z
    return gl, Xp, a, z, Zp


def quantile(xs, q):
    """线性插值分位数(numpy 默认口径), xs 需已排序."""
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def gpu_state():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory,"
                             "memory.used,clocks.sm", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"[warn] 读不到 nvidia-smi: {e}"


def call(name, bt, bh, w, Zp, pos, a, Y=None):
    return FN[name](Zp, pos, a, Y=Y, block_t=bt, block_h=bh, num_warps=w,
                    check_pos=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=("prefill", "decode"), default="prefill")
    ap.add_argument("--csv", default=None, help="逐轮样本落盘路径")
    args = ap.parse_args()

    T = 8192 if args.shape == "prefill" else 8
    gl, Xp, a, z, Zp = build(T)
    tkp = int(gl.tk_pad.item())
    print(f"shape={args.shape} T={T} K={K} E={E} B={B} H={H} "
          f"Zp={DT} a={AT}")
    print(f"tk_pad={tkp} perm={gl.perm.numel()} Xp={tuple(Xp.shape)}")

    ref = call("v1", 16, 128, 8, Zp, gl.pos, a)
    orc = combine_oracle(Zp, gl.pos, a)
    err = (ref.to(torch.float64) - orc).abs().max().item()
    gg = combine_gather(Zp, gl.pos, a)
    dg = (ref.to(torch.float64) - gg.to(torch.float64)).abs().max().item()
    print(f"max|v1-oracle| = {err:.3e}   max|v1-gather| = {dg:.3e}")
    print("  注: fp32 权重下 kernel 的 FMA 比 gather 少一次舍入, bf16 输出可能差 1 ulp")
    print("      (|值|≈3 时 bf16 ulp = 0.031, 故 3.1e-2 就是 1 ulp);")
    print("      这是信息项, 不是判据. 判据只有下面的 v2 vs v1 位级相等.")

    # ---- 位级断言: 失败立刻中止, 不进入计时 -------------------------------
    Y = torch.empty_like(ref)
    bad = []
    for name, bt, bh, w in PAIR + EXPLORE:
        got = call(name, bt, bh, w, Zp, gl.pos, a, Y=Y)
        ok = torch.equal(got, ref)
        print(f"  位级 {name}({bt},{bh},{w}) = {ok}")
        if not ok:
            bad.append((name, bt, bh, w))
    if bad:
        print(f"[FATAL] 位级不等: {bad}; 中止, 不进入计时", file=sys.stderr)
        return 1

    if os.environ.get("QUICK") == "1":
        print("\nQUICK=1: 干跑通过(位级/形状/信封), 未计时")
        return 0
    if os.environ.get("BENCH") != "1":
        print("\nfunctional only: 未计时 (共享机请保持此模式)")
        return 0

    print("\nGPU 状态(独占窗口应 <10%):")
    print(gpu_state())

    moved = (T * K * H + T * H) * 2                     # 读 TK 行 + 写 T 行
    ruler_out = torch.empty_like(Zp)
    ruler_bytes = 2 * Zp.numel() * 2                    # 顺序 copy: 读 + 写

    def ruler():
        ruler_out.copy_(Zp)

    samples = {c: [] for c in PAIR + EXPLORE}
    api_samples = {c: [] for c in PAIR}
    r_samples = []
    for r in range(ROUNDS):
        order = PAIR if r % 2 == 0 else PAIR[::-1]      # 严格 ABBA
        for c in order:                                  # 先配对, 再探索点
            name, bt, bh, w = c
            samples[c].append(do_bench(lambda: call(name, bt, bh, w, Zp, gl.pos, a, Y)))
        for c in EXPLORE:
            name, bt, bh, w = c
            samples[c].append(do_bench(lambda: call(name, bt, bh, w, Zp, gl.pos, a, Y)))
        for c in PAIR:                                   # 完整 API: Y=None
            name, bt, bh, w = c
            api_samples[c].append(do_bench(lambda: call(name, bt, bh, w, Zp, gl.pos, a)))
        r_samples.append(do_bench(ruler))

    r_med = statistics.median(r_samples)
    r_bw = ruler_bytes / (r_med * 1e-3) / 1e9

    print(f"\n标尺(顺序copy {ruler_bytes/2**20:.0f}MiB): {r_med*1e3:.1f}us  "
          f"{r_bw:.1f} GB/s   各轮: {[round(x*1e3, 1) for x in r_samples]}")

    print(f"\n{'var':>4} {'bt':>3} {'bh':>4} {'w':>2} {'med_us':>8} {'Q1':>7} "
          f"{'Q3':>7} {'IQR/med':>8} {'GB/s':>7} {'占标尺':>7} {'api_us':>8}")
    for c in PAIR + EXPLORE:
        name, bt, bh, w = c
        xs = sorted(samples[c])
        med = statistics.median(xs)
        q1, q3 = quantile(xs, 0.25), quantile(xs, 0.75)
        bw = moved / (med * 1e-3) / 1e9
        api = f"{statistics.median(api_samples[c])*1e3:8.1f}" if c in api_samples else "     n/a"
        tag = "" if c in PAIR else "  <- 探索点"
        print(f"{name:>4} {bt:>3} {bh:>4} {w:>2} {med*1e3:>8.1f} {q1*1e3:>7.1f} "
              f"{q3*1e3:>7.1f} {(q3-q1)/med*100:>7.1f}% {bw:>7.1f} "
              f"{bw/r_bw*100:>6.1f}% {api}{tag}")

    a_c, b_c = PAIR[0], PAIR[1]
    ratios = [y / x for x, y in zip(samples[a_c], samples[b_c])]   # 逐轮配对
    ratios.sort()
    print(f"\n配对加速比 {b_c[0]}/{a_c[0]} (逐轮比, n={len(ratios)}): "
          f"median {statistics.median(ratios):.3f}x  "
          f"[{ratios[0]:.3f}, {ratios[-1]:.3f}]")
    print("口径: kernel-only 复用 Y; 不 flush L2; 每轮一个样本; 分位数线性插值")
    print("判据: IQR/med <= 5% 才算有效; 标尺仅作异常检测, 不作天花板")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as f:
            f.write("kind,variant,bt,bh,w,round,ms\n")
            for c, xs in samples.items():
                for i, v in enumerate(xs):
                    f.write(f"kernel,{c[0]},{c[1]},{c[2]},{c[3]},{i},{v:.6f}\n")
            for c, xs in api_samples.items():
                for i, v in enumerate(xs):
                    f.write(f"api,{c[0]},{c[1]},{c[2]},{c[3]},{i},{v:.6f}\n")
            for i, v in enumerate(r_samples):
                f.write(f"ruler,-,0,0,0,{i},{v:.6f}\n")
        print(f"逐轮样本写入 {args.csv}")
    return 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
