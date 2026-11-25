"""
combine 的双模式脚本.

默认: 只验证跑通与数值, 不打印时间 (适配共享机).
BENCH=1: 计时, 交错跑 A/B, 输出中位数与带宽; 只在独占窗口使用.
"""
import os
import statistics

import torch

from ops.triton.combine import combine_tokens
from ops.triton.pipeline import organize_tokens
from reference.combine_det import combine_gather, combine_oracle
from triton_cuda_test.triton_token_gather import do_bench

DEV = torch.device("cuda")
T, K, E, B, H = 8192, 8, 64, 64, 2048
DT = torch.bfloat16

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

    ms_k = [do_bench(lambda: combine_tokens(Zp, gl.pos, a)) for _ in range(3)]
    ms_g = [do_bench(lambda: combine_gather(Zp, gl.pos, a)) for _ in range(3)]
    print(f"kernel median {statistics.median(ms_k)*1e3:8.1f} us")
    print(f"gather median {statistics.median(ms_g)*1e3:8.1f} us")

    b = 2
    moved = (T * K * H + T * H) * b
    print(f"逻辑搬运{moved/2**20:.1f}MiB 有效带宽"
          f"{moved/(statistics.median(ms_k)*1e-3)/1e9:.1f} GB/s")

if __name__ == "__main__":
    torch.manual_seed(0)
    main()