"""ncu 的单点入口: 每进程只跑一个配置, 目标 launch 只一次.

ncu 侧需要"跳过预热 + 只采一次", 所以这里不做批量, 只跑一个点:

  PYTHONPATH=. python scripts/profile_combine.py --variant v2 --bt 16 --bh 128 --w 8

配合:
  ncu --launch-skip 3 --launch-count 1 \
      --kernel-name regex:kernel_combine_tokens_v2 --metrics ... \
      python scripts/profile_combine.py --variant v2 --bt 16 --bh 128 --w 8

末尾会打印一行 PROFILE ..., 以及 regs/spills/smem, 用来确认被采的二进制
与 docs/determinism.md 15.9 的画像表是同一个(dtype 与配置都必须对上).
"""
import argparse

import torch
import triton

from ops.triton.combine import (combine_tokens, combine_tokens_v2,
                                kernel_combine_tokens, kernel_combine_tokens_v2)
from ops.triton.pipeline import organize_tokens

DEV = torch.device("cuda")
K, E, B, H = 8, 64, 64, 2048
DT = torch.bfloat16
AT = torch.float32
FN = {"v1": combine_tokens, "v2": combine_tokens_v2}
KERN = {"v1": kernel_combine_tokens, "v2": kernel_combine_tokens_v2}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("v1", "v2"), required=True)
    ap.add_argument("--bt", type=int, default=16)
    ap.add_argument("--bh", type=int, default=128)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--shape", choices=("prefill", "decode"), default="prefill")
    args = ap.parse_args()

    T = 8192 if args.shape == "prefill" else 8
    gl, a, Zp = build(T)
    Y = torch.empty((T, H), dtype=DT, device=DEV)

    def once():
        return FN[args.variant](Zp, gl.pos, a, Y=Y, block_t=args.bt,
                                block_h=args.bh, num_warps=args.w,
                                check_pos=False)

    once()
    torch.cuda.synchronize()

    # 取被采二进制自身的元数据, 与画像表对账
    grid = (triton.cdiv(T, args.bt), triton.cdiv(H, args.bh))
    if args.variant == "v1":
        ck = KERN["v1"][grid](Zp, gl.pos, a, Y, T, H, Zp.shape[0], K=K,
                              BLOCK_H=args.bh, BLOCK_T=args.bt, num_warps=args.w)
    else:
        ck = KERN["v2"][grid](Zp, gl.pos, a, Y, T, H, Zp.shape[0], K=K,
                              BLOCK_K=triton.next_power_of_2(K),
                              BLOCK_H=args.bh, BLOCK_T=args.bt, num_warps=args.w)
    print(f"binary: regs={ck.n_regs} spills={ck.n_spills} "
          f"smem={ck.metadata.shared} dtypes=Zp:{DT} a:{AT} pos:int32")

    for _ in range(args.warmup):
        once()
    torch.cuda.synchronize()

    for _ in range(args.iters):
        once()
    torch.cuda.synchronize()

    print(f"PROFILE variant={args.variant} bt={args.bt} bh={args.bh} w={args.w} "
          f"shape={args.shape} T={T} warmup={args.warmup} iters={args.iters}")
    # 本进程里同名 kernel 的 launch 顺序: [0]=功能跑 [1]=元数据 [2..2+warmup-1]=预热
    # [warmup+2]=目标. ncu 用 --launch-skip 跳过前面这些.
    print(f"launch_skip={args.warmup + 2} launch_count={args.iters}")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
