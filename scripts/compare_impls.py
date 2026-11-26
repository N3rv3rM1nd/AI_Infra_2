"""四路组件对照: PyTorch gather / 上游 vLLM moe_sum / 我们的 v1 / v2.

计划 §八.2 要求"PyTorch 参考、自己的正确初版、优化版、可运行上游实现"对照,
指标含延迟、kernel 数、workspace/中间张量、误差与重复性. 本脚本一次给全.

用法:
  # 只取与"负载"无关的列(kernel 数 / 中间张量 / 误差 / 位级), 可在共享机跑
  PYTHONPATH=. python scripts/compare_impls.py --no-timing

  # 完整对照(含延迟), **只在独占窗口跑**, 否则数字不可入档
  PYTHONPATH=. python scripts/compare_impls.py --rounds 7 --csv /tmp/cmp.csv

注意两件事, 引用结果时必须一起说:
  1. `gather` 与 `moe_sum` 两路都要先把槽输出 materialize 成 [T,K,H] 再归约,
     所以它们的延迟里含 268 MB 的中间张量写读; 我们的 kernel 直接把
     Zp[tk_pad,H] + pos 读成结果, 没有这个中间量. 这不是"算法更优", 是
     接口不同(我们吃 pos, 上游吃已加权张量), 比较时必须写明口径.
  2. `moe_sum` 只做 topk 维求和, 是"隔离的上游归约实现", 不是整条 vLLM 路径.
"""
import argparse
import statistics
import sys

import torch

from ops.triton.combine import combine_tokens, combine_tokens_v2
from ops.triton.pipeline import organize_tokens
from reference.combine_det import combine_gather, combine_oracle
from triton_cuda_test.triton_token_gather import do_bench

DEV = torch.device("cuda")
K, E, B, H = 8, 64, 64, 2048
DT = torch.bfloat16
AT = torch.float32


def build(T):
    g = torch.Generator().manual_seed(0)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    eid = torch.stack(rows).to(DEV)
    X = torch.randn(T, H, generator=g).to(DT).to(DEV)
    gl, _ = organize_tokens(eid, X, B, E)
    a = torch.rand(T, K, generator=g).to(AT).to(DEV)
    g2 = torch.Generator().manual_seed(1)
    z = torch.randn(T, K, H, generator=g2).to(DT).to(DEV)
    Zp = torch.zeros((gl.perm.numel(), H), dtype=DT, device=DEV)
    Zp[gl.pos.long()] = z
    return gl, a, Zp


def quantile(xs, q):
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def count_kernels(fn):
    """一次调用产生的 CUDA kernel 数(含 torch 自己的). 失败返回 -1."""
    try:
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        n = 0
        for e in prof.events():
            dt = getattr(e, "device_type", None)
            if dt is not None and "CUDA" in str(dt):
                n += 1
        return n
    except Exception as e:                      # noqa: BLE001
        print(f"  [warn] kernel 计数失败: {type(e).__name__}: {e}")
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--no-timing", action="store_true",
                    help="跳过计时(共享机用), 只报 kernel 数/中间张量/误差")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    T = args.T
    gl, a, Zp = build(T)
    pos = gl.pos
    moved = (T * K * H + T * H) * 2

    # 上游两路的输入: 已经加权的槽输出, 需要 materialize [T,K,H]
    x = (Zp[pos.long()] * a[:, :, None]).to(DT)
    x32 = x.float()
    out_vllm = torch.empty((T, H), dtype=x.dtype, device=DEV)

    impls = {}

    def add(name, fn, extra_bytes, note):
        impls[name] = (fn, extra_bytes, note)

    add("gather", lambda: combine_gather(Zp, pos, a), T * K * H * 2 + T * H * 2,
        "torch 索引 + 乘法 + sum; 中间张量 [T,K,H]")
    try:
        from vllm import _custom_ops as vops

        def run_moe_sum():
            vops.moe_sum(x, out_vllm)
            return out_vllm

        add("vllm_moe_sum", run_moe_sum, T * K * H * 2 + T * H * 2,
            "上游隔离归约; 输入已加权, 不含 gather 成本")
        have_vllm = True
    except Exception as e:                        # noqa: BLE001
        print(f"[warn] 没有可用的 vllm._custom_ops({type(e).__name__}), 跳过该路")
        have_vllm = False

    Y = torch.empty((T, H), dtype=DT, device=DEV)
    add("v1", lambda: combine_tokens(Zp, pos, a, Y=Y, check_pos=False), 0,
        "本项目正确初版; 直接吃 pos, 无中间张量")
    add("v2", lambda: combine_tokens_v2(Zp, pos, a, Y=Y, check_pos=False), 0,
        "本项目优化版(预取 + tl.gather 取列)")

    orc = combine_oracle(Zp, pos, a)
    ref_v1 = combine_tokens(Zp, pos, a, Y=Y, check_pos=False)

    rows = []
    print(f"\nT={T} K={K} H={H} Zp={DT} a={AT}  逻辑搬运 {moved/2**20:.1f} MiB")
    print(f"{'impl':>14} {'kernels':>8} {'extra_MiB':>10} {'med_us':>9} "
          f"{'IQR%':>6} {'GB/s':>8} {'max|vs_oracle|':>15} {'bitwise_v1':>10}")
    for name, (fn, extra_bytes, note) in impls.items():
        nk = count_kernels(fn)
        got = fn()
        err = (got.to(torch.float64) - orc).abs().max().item()
        eq = "n/a" if got.shape != ref_v1.shape else str(torch.equal(got, ref_v1))

        if args.no_timing:
            med = iqr = bw = float("nan")
        else:
            xs = [do_bench(fn) for _ in range(args.rounds)]
            med = statistics.median(xs) * 1e3
            q1, q3 = quantile(xs, 0.25) * 1e3, quantile(xs, 0.75) * 1e3
            iqr = (q3 - q1) / med * 100
            bw = moved / (med * 1e-6) / 1e9
            rows.append(dict(impl=name, kernels=nk, extra_bytes=extra_bytes,
                             med_us=med, iqr_pct=iqr, gbps=bw,
                             err=err, bitwise_v1=eq, note=note))

        print(f"{name:>14} {nk:>8} {extra_bytes/2**20:>10.1f} {med:>9.1f} "
              f"{iqr:>6.1f} {bw:>8.1f} {err:>15.3e} {eq:>10}")

    if args.no_timing:
        print("\n[no-timing] 未计时: 延迟列留空. "
              "计时必须在独占窗口跑, 否则不可入档.")
    if args.csv and rows:
        import csv as _csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"逐项写入 {args.csv}")
    return 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
