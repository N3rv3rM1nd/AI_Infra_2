"""读编译产物: regs/spills/smem/占用率, 以及 SASS 里全局 load 的宽度与分布.

不测时间, 不依赖独占窗口. 用法:
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/inspect_kernel.py \
      --out /tmp/regs.csv
  # 额外落盘 PTX, 并用 cuobjdump 反汇编出 SASS
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/inspect_kernel.py \
      --out /tmp/regs.csv --dump /tmp/kdump --sass

注意: PTX 的 load 计数没有意义(pTXas 会 CSE 与重排, 实测 136 条 -> 24 条),
      所以只报 SASS。PTX 仅落盘供人读。
"""

import argparse
import csv
import os
import shutil
import subprocess
import tempfile

import torch
import triton

from ops.triton.combine import kernel_combine_tokens, kernel_combine_tokens_v2

DEV = torch.device("cuda")

# GA102 / A40 每 SM 的资源. 换卡必须改.
REGS_PER_SM = 65536
THREADS_PER_SM = 1536
SMEM_PER_SM = 100 * 1024
MAX_CTA_PER_SM = 32

VARIANTS = {"v1": kernel_combine_tokens, "v2": kernel_combine_tokens_v2}
CFGS = [(bt, bh, w)
        for bt in (8, 16, 32)
        for bh in (64, 128, 256, 512)
        for w in (4, 8, 16)]


def make_data(T, K, H, seed=0):
    n_rows = T * K
    g = torch.Generator().manual_seed(seed)
    Zp = torch.randn(n_rows, H, generator=g).to(DEV).to(torch.bfloat16)
    pos = torch.randint(0, n_rows, (T, K), generator=g).to(DEV).to(torch.int32)
    a = torch.rand(T, K, generator=g).to(DEV).to(torch.float32)
    Y = torch.empty((T, H), dtype=Zp.dtype, device=DEV)
    return Zp, pos, a, Y, n_rows


def occupancy(n_regs, num_warps, smem):
    """按 256 寄存器粒度向上取整, 返回 (CTA/SM, warp/SM, 限制项)."""
    threads = num_warps * 32
    regs_cta = -(-n_regs * threads // 256) * 256
    lim = {
        "regs": REGS_PER_SM // regs_cta,
        "threads": THREADS_PER_SM // threads,
        "smem": SMEM_PER_SM // max(smem, 1),
        "cta": MAX_CTA_PER_SM,
    }
    name, ctas = min(lim.items(), key=lambda kv: kv[1])
    ctas = max(ctas, 1)
    return ctas, ctas * num_warps, name


def find_cuobjdump():
    # Triton 自带一份, 和 ptxas 同目录; 机器 PATH 里通常没有
    root = os.path.dirname(triton.__file__)
    for name in ("cuobjdump", "cuobjdump.exe"):
        p = os.path.join(root, "backends", "nvidia", "bin", name)
        if os.path.exists(p):
            return p
    exe = shutil.which("cuobjdump")
    if exe:
        return exe
    for var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(var)
        if not home:
            continue
        for name in ("cuobjdump", "cuobjdump.exe"):
            p = os.path.join(home, "bin", name)
            if os.path.exists(p):
                return p
    return None


def _strip_sass_pred(code):
    """SASS 的谓词前缀是 @!P1 / @P1, 不剥掉的话带 mask 的 load 一条都数不到."""
    if code.startswith("@"):
        parts = code.split(None, 1)
        return parts[1] if len(parts) > 1 else ""
    return code


def sass_stats(exe, cubin, path):
    """返回 (LDG 总数, 128位条数, 标量条数, 最长连续 LDG 段), 失败返回 (None, 原因)."""
    with open(path, "wb") as f:
        f.write(cubin)
    res = subprocess.run([exe, "-sass", path], capture_output=True, text=True)
    if res.returncode != 0:
        return None, res.stderr.strip()[:80]

    n_ldg = n_v128 = n_scalar = run = best = 0
    for line in res.stdout.splitlines():
        code = line.strip()
        if "*/" in code:                      # /*0120*/  LDG.E R4, [R6.64] ;
            code = code.split("*/", 1)[1].strip()
        code = _strip_sass_pred(code)
        if code.startswith("LDG"):
            n_ldg += 1
            run += 1
            best = max(best, run)
            if ".128" in code:
                n_v128 += 1
            else:
                n_scalar += 1
        elif code.startswith(("FFMA", "FADD", "FMUL", "HFMA2")):
            run = 0
    return (n_ldg, n_v128, n_scalar, best), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="regs.csv")
    ap.add_argument("--dump", default=None, help="PTX/cubin 落盘目录")
    ap.add_argument("--sass", action="store_true", help="用 cuobjdump 反汇编")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--H", type=int, default=2048)
    args = ap.parse_args()

    dump_dir = args.dump or tempfile.mkdtemp(prefix="kdump_")
    os.makedirs(dump_dir, exist_ok=True)

    cuobjdump = find_cuobjdump() if args.sass else None
    if args.sass and cuobjdump is None:
        print("[warn] 找不到 cuobjdump, 跳过 SASS")

    T, K, H = args.T, args.K, args.H
    Zp, pos, a, Y, n_rows = make_data(T, K, H)
    block_k = triton.next_power_of_2(K)
    # a 的 dtype 是 kernel 的 specialization 参数, 与 bench/profile 必须一致,
    # 否则画像表对应的不是被计时的那个二进制.
    assert a.dtype == torch.float32, f"a 应为 fp32(对齐 vLLM router), 实际 {a.dtype}"
    print(f"dtypes: Zp={Zp.dtype} a={a.dtype} pos={pos.dtype}")

    rows = []
    hdr = (f"{'var':>4} {'bt':>3} {'bh':>4} {'w':>2} {'regs':>5} {'spill':>5} "
           f"{'smem':>6} {'CTA':>3} {'warp':>4} {'lim':>7} "
           f"{'ldg':>4} {'v128':>5} {'scal':>5} {'run':>4}")
    print(hdr)
    for name, kern in VARIANTS.items():
        for bt, bh, w in CFGS:
            grid = (triton.cdiv(T, bt), triton.cdiv(H, bh))
            try:
                if name == "v1":
                    ck = kern[grid](Zp, pos, a, Y, T, H, n_rows, K=K,
                                    BLOCK_H=bh, BLOCK_T=bt, num_warps=w)
                else:
                    ck = kern[grid](Zp, pos, a, Y, T, H, n_rows, K=K,
                                    BLOCK_K=block_k,
                                    BLOCK_H=bh, BLOCK_T=bt, num_warps=w)
            except Exception as e:
                print(f"{name:>4} {bt:>3} {bh:>4} {w:>2}  ERROR "
                      f"{type(e).__name__}: {str(e)[:50]}")
                continue

            n_regs, n_spills = ck.n_regs, ck.n_spills
            smem = ck.metadata.shared
            ctas, warps, lim = occupancy(n_regs, w, smem)

            with open(os.path.join(dump_dir, f"{name}_bt{bt}_bh{bh}_w{w}.ptx"),
                      "w", encoding="utf-8") as f:
                f.write(ck.asm["ptx"])

            s_ldg = s_v128 = s_scalar = s_run = -1
            if cuobjdump:
                got, err = sass_stats(
                    cuobjdump, ck.asm["cubin"],
                    os.path.join(dump_dir, f"{name}_bt{bt}_bh{bh}_w{w}.cubin"))
                if got:
                    s_ldg, s_v128, s_scalar, s_run = got
                else:
                    print(f"[warn] {name} bt{bt} bh{bh} w{w} SASS 失败: {err}")

            rows.append(dict(variant=name, bt=bt, bh=bh, num_warps=w,
                             regs=n_regs, spills=n_spills, smem=smem,
                             ctas=ctas, warps=warps, limiter=lim,
                             sass_ldg=s_ldg, sass_ldg_v128=s_v128,
                             sass_ldg_scalar=s_scalar, sass_ldg_run=s_run))
            print(f"{name:>4} {bt:>3} {bh:>4} {w:>2} {n_regs:>5} {n_spills:>5} "
                  f"{smem:>6} {ctas:>3} {warps:>4} {lim:>7} "
                  f"{s_ldg:>4} {s_v128:>5} {s_scalar:>5} {s_run:>4}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"\n写出 {args.out} ({len(rows)} 行); 落盘目录 {dump_dir}")

    for name in VARIANTS:
        ok = [r for r in rows if r["variant"] == name and r["spills"] == 0]
        top = sorted(ok, key=lambda r: (-r["warps"], r["sass_ldg"]))[:3]
        print(f"[{name}] 无 spill 且 warp/SM 最高: "
              f"{[(r['bt'], r['bh'], r['num_warps'], r['warps'],
                  r['regs'], r['smem']) for r in top]}")


if __name__ == "__main__":
    main()
