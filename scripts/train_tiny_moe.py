"""W6 T3: TinyMoELM 最小训练与三档验证脚本 (L2 连续训练/resume + L3 跨后端路由归因).

用法示例:
  # 1) L2 连续训练 150 步 (Triton + BF16 混精)
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 150 --amp

  # 2) L2 均衡损失消融 (对比 aux_alpha=0.0 是否出现负载偏斜)
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 150 --aux-alpha 0.0

  # 3) L2 ckpt / resume 逐位一致验证 (先跑 0->50 存盘, 再续跑 50->100, 对照 0->100 直通)
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 50 --save-ckpt /tmp/moe_50.pt
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 100 --resume /tmp/moe_50.pt

  # 4) L3 跨后端 50 步三源归因 (记录首次发生 Top-K 路由计数分叉的 step)
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --mode compare --steps 50
"""
import argparse
import math
import os
import time

import torch

from adapters.moe_train_layer import stats_MoE
from models.tiny_moe_lm import TinyMoEConfig, TinyMoELM


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== TODO 1: 构造可学合成数据 ====================
def make_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    gen: torch.Generator,
    device: torch.device,
    period: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成周期拷贝 next-token 批次 (input_ids[B, S], targets[B, S])"""
    tokens_repeat = torch.randint(0, vocab_size, size=(batch_size, period), 
                                  generator=gen, device="cpu")# generator绑定设备 默认cpu
    # input_ids = torch.cat(
    #     [tokens_repeat for _ in range((seq_len + period) // period)],
    #     dim=-1
    # )
    seq = tokens_repeat.repeat(1, (seq_len + period) // period)[:, :seq_len + 1].to(device=device)
    return seq[:, :-1], seq[:, 1:]


# ==================== TODO 2: 参数分组 AdamW + Warmup/Cosine LR ====================
def build_optimizer(model: TinyMoELM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """构造两组参数: 2D 非路由/非嵌入权重用 weight_decay, 其余(1D/norm/bias/gate)用 0.0"""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.dim() >= 2 and not any(k in name.lower() for k in (".moe.gate.", "emb")):
                decay.append(p)
            else:
                no_decay.append(p)

    n_group = sum(p.numel() for p in decay) + sum(p.numel() for p in no_decay)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_group == n_trainable, f"拆分后训练参数总量变化"
    
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0}
    ], lr=lr)


def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    """线性 warmup + 余弦退火学习率"""
    lr = 0.0
    if step < warmup_steps:
        lr = max_lr * (step + 1) / max(1, warmup_steps)
    else: 
        lr = (min_lr + 0.5 * (max_lr - min_lr) * 
             (1 + math.cos(math.pi * min(1.0, max(0, (step - warmup_steps) / max(1, total_steps - warmup_steps))))))
    return lr


# ==================== TODO 3: 三类梯度范数统计 ====================
@torch.no_grad()
def grad_group_norms(model: TinyMoELM) -> dict[str, float]:
    """分别计算 embed / router / experts 三组参数的 L2 梯度范数"""
    sq_sums = {"embed": 0.0, "router": 0.0, "experts": 0.0}

    for name, p in model.named_parameters():
        if p.grad is None:
            continue

        if "tok_emb" in name or "pos_emb" in name:
            group = "embed"
        elif ".experts." in name:
            group = "experts"
        elif ".gate." in name:
            group = "router"
        else:
            continue

        g = p.grad.float()  # bf16 易丢小平方项，fp16 易上溢
        sq_sums[group] += g.pow(2).sum().item()

    return {k: math.sqrt(v) for k, v in sq_sums.items()}


# ==================== TODO 4: 原子 Checkpoint 保存与恢复 ====================
def save_ckpt(path: str, model: TinyMoELM, opt: torch.optim.Optimizer,
              step: int, data_gen: torch.Generator):
    """原子写盘保存训练完整状态"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "data_gen": data_gen.get_state(),
        "optimizer": opt.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_ckpt(path: str, model: TinyMoELM, opt: torch.optim.Optimizer,
              data_gen: torch.Generator, device: torch.device) -> int:
    """
    加载 checkpoint 并恢复全部状态
    返回下一个应执行的 start_step (= ckpt['step'] + 1)
    """
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False) 
    # 落盘cpu防止显存翻倍 加上weights_only防止反序列化自定义状态报错
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["optimizer"])
    data_gen.set_state(checkpoint["data_gen"].cpu())

    torch.set_rng_state(checkpoint["cpu_rng"].cpu())
    if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
    return int(checkpoint["step"]) + 1


# ==================== TODO 5: 单步训练 (支持 grad_accum + autocast + 计时) ====================
def train_step(
    model: TinyMoELM,
    opt: torch.optim.Optimizer,
    data_gen: torch.Generator,
    cfg: TinyMoEConfig,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    use_amp: bool,
    device: torch.device,
) -> dict:
    """执行 1 个 optimizer step (包含 grad_accum 个微批).

    要求 (锻炼 autocast / grad_accum 缩放 / clip_grad_norm_ / CUDA Event 计时):
      1. opt.zero_grad(set_to_none=True), 用 CUDA Event (start/end) 包住整个 step
      2. 循环 grad_accum 次:
         - 调 make_batch 取 (input_ids, targets)
         - 在 torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp) 内调:
             _, total_loss, aux_loss, stats_ls = model(input_ids, target=targets)
         - 反传 (total_loss / grad_accum).backward()
         - 累加日志用的 ce_loss (= total_loss - cfg.aux_loss_coef * aux_loss)、aux_loss 与各层 counts
      3. 循环外:
         - 计算 gnorms = grad_group_norms(model)
         - torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
         - opt.step()
      4. 记录 step_ms (end.synchronize(), start.elapsed_time(end)) 与 peak_mb (max_memory_allocated / 1024**2)
      5. 返回 dict: {"ce": float, "aux": float, "total": float, "gnorms": gnorms,
                     "stats": stats_ls, "step_ms": float, "peak_mb": float}
    """
    use_cuda = device.type == "cuda"
    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    else:
        t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    micro_batch = batch_size // grad_accum
    assert batch_size % grad_accum == 0, f"有样本被浪费"

    ce_val, aux_val, total_val = 0.0, 0.0, 0.0
    layer_counts = None
    for _ in range(grad_accum):
        inputs, targets = make_batch(micro_batch, seq_len, cfg.vocab_size,
                                        gen=data_gen, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, loss, aux_total_loss, stats_ls = model(inputs, targets)
        (loss / grad_accum).backward() # 微批次更新梯度需要加权
        total_val += loss.detach().item() / grad_accum
        aux_val += aux_total_loss.detach().item() / grad_accum
        ce_val += (loss - cfg.aux_loss_coef * aux_total_loss).detach().item() / grad_accum
        if layer_counts is None:
            layer_counts = [s.counts.detach().clone() for s in stats_ls]
        else:
            for c, s in zip(layer_counts, stats_ls):
                c += s.counts.detach()
    agg_stats = [stats_MoE(counts=c, load_ratio=c.max() / c.sum().clamp(min=1e-9)) for c in layer_counts]    
    group_norms = grad_group_norms(model) # 记录用
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
    
    opt.step()
    if use_cuda:
        end.record()
        end.synchronize()
        step_ms = start.elapsed_time(end)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        step_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = 0.0


    return {"ce": ce_val, "aux": aux_val, "total": total_val, 
            "gnorms": group_norms, "stats": agg_stats, 
            "step_ms": step_ms, "peak_mb": peak_mb}

# ==================== 驱动入口 (L2 连续训练 & L3 跨后端归因, 已写好) ====================
def build_config(args, backend: str, device: torch.device) -> TinyMoEConfig:
    return TinyMoEConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len,
        n_layers=args.n_layers,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        n_heads=args.n_heads,
        num_experts=args.num_experts,
        top_k=args.top_k,
        norm_topk_prob=args.norm_topk_prob,
        block_size=args.block_size,
        moe_backend=backend,
        aux_loss_coef=args.aux_alpha,
        dtype=torch.float32,
        device=device,
    )


def run_train(args):
    device = torch.device("cuda")
    set_seed(args.seed)
    cfg = build_config(args, args.backend, device)
    model = TinyMoELM(cfg)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.wd)
    data_gen = torch.Generator().manual_seed(args.seed + 1000)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Init] backend={args.backend} params={n_params / 1e6:.3f}M amp={args.amp} "
          f"T_micro={args.batch_size * args.seq_len} grad_accum={args.grad_accum} aux_alpha={args.aux_alpha}")

    start_step = 0
    if args.resume:
        start_step = load_ckpt(args.resume, model, opt, data_gen, device)
        print(f"[Resume] loaded {args.resume}, continue from step {start_step}")

    stop_step = args.stop_at if args.stop_at > 0 else args.steps
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(start_step, stop_step):
        lr = get_lr(step, args.steps, args.lr, args.lr * 0.1, warmup_steps=min(15, args.steps // 5))
        for pg in opt.param_groups:
            pg["lr"] = lr

        rec = train_step(
            model, opt, data_gen, cfg,
            args.batch_size, args.seq_len, args.grad_accum, args.amp, device,
        )
        if step % args.log_every == 0 or step == stop_step - 1:
            ratios = [round(s.load_ratio.item(), 3) for s in rec["stats"]]
            gn = rec["gnorms"]
            print(
                f"step {step:04d} | lr={lr:.2e} | ce={rec['ce']:.4f} aux={rec['aux']:.4f} | "
                f"gn(emb/rtr/exp)=({gn['embed']:.3f}/{gn['router']:.3f}/{gn['experts']:.3f}) | "
                f"load_max={ratios} | {rec['step_ms']:.2f}ms | peak={rec['peak_mb']:.1f}MB"
            )

    if args.save_ckpt:
        save_ckpt(args.save_ckpt, model, opt, stop_step - 1, data_gen)
        print(f"[Saved] checkpoint -> {args.save_ckpt}")


def run_compare(args):
    """L3: 同初始权重 + 同数据流, 对比 triton vs ref 多步轨迹并定位首次路由分叉步."""
    device = torch.device("cuda")
    set_seed(args.seed)
    cfg_r = build_config(args, "ref", device)
    cfg_t = build_config(args, "triton", device)
    m_ref = TinyMoELM(cfg_r)
    m_tri = TinyMoELM(cfg_t)
    m_tri.load_state_dict(m_ref.state_dict(), strict=True)

    opt_r = build_optimizer(m_ref, lr=args.lr, weight_decay=args.wd)
    opt_t = build_optimizer(m_tri, lr=args.lr, weight_decay=args.wd)
    gen_r = torch.Generator().manual_seed(args.seed + 1000)
    gen_t = torch.Generator().manual_seed(args.seed + 1000)

    first_flip_step = None
    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, args.lr * 0.1, warmup_steps=min(15, args.steps // 5))
        for opt in (opt_r, opt_t):
            for pg in opt.param_groups:
                pg["lr"] = lr

        rec_r = train_step(m_ref, opt_r, gen_r, cfg_r, args.batch_size, args.seq_len, 1, args.amp, device)
        rec_t = train_step(m_tri, opt_t, gen_t, cfg_t, args.batch_size, args.seq_len, 1, args.amp, device)

        counts_match = all(
            torch.equal(sr.counts, st.counts) for sr, st in zip(rec_r["stats"], rec_t["stats"])
        )
        if not counts_match and first_flip_step is None:
            first_flip_step = step

        if step % args.log_every == 0 or step == first_flip_step or step == args.steps - 1:
            d_ce = abs(rec_t["ce"] - rec_r["ce"])
            d_aux = abs(rec_t["aux"] - rec_r["aux"])
            tag = " <--- FIRST ROUTE DIFF" if step == first_flip_step else ""
            print(
                f"step {step:03d} | ce_tri={rec_t['ce']:.4f} ce_ref={rec_r['ce']:.4f} | "
                f"|Δce|={d_ce:.3e} |Δaux|={d_aux:.3e} | counts_eq={counts_match}{tag}"
            )

    print(f"[L3 Summary] first_route_diff_step = {first_flip_step} (out of {args.steps} steps)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "compare"], default="train")
    p.add_argument("--backend", choices=["triton", "ref"], default="triton")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--intermediate-size", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--num-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--norm-topk-prob", action="store_true")
    p.add_argument("--aux-alpha", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "compare":
        run_compare(args)
    else:
        run_train(args)