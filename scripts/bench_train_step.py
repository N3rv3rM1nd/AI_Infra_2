"""W6 T4: 大 Token 数训练步显存账本、结构指标与分段耗时剖析脚本.

用途:
  1. 扫描 T = 512 / 2048 / 4096 / 8192, 实测三节点显存并与理论公式对账 (共享卡也 100% 准确)
  2. 用 torch.profiler 统计单步 CUDA kernel launch 总数、D2H 同步次数与 Top 热点算子
  3. 给出 CUDA Event 稳态延迟 median / Q1-Q3 / tokens/s (共享卡结果仅标 [非正式], 正式 A/B 在独占窗口跑)

用法:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp --tokens 512,2048,4096,8192 --profile-T 4096
"""
import argparse
import statistics

import torch
from torch.profiler import ProfilerActivity, profile, record_function, DeviceType

from models.tiny_moe_lm import TinyMoEConfig, TinyMoELM


# ==================== 已写好: 大 Token 场景与模型构造 ====================
def build_config(args, device: torch.device) -> TinyMoEConfig:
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
        moe_backend="triton",
        aux_loss_coef=args.aux_alpha,
        dtype=torch.float32,
        device=device,
        use_grouped_mm=args.grouped_mm,
        grouped_mm_backend=args.grouped_backend,
    )


def make_big_token_batch(
    total_tokens: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按目标总 token 数 T 构造固定批次 (input_ids[B, S], targets[B, S]), 满足 B * S == T."""
    assert total_tokens % seq_len == 0, f"total_tokens={total_tokens} 必须能被 seq_len={seq_len} 整除"
    batch_size = total_tokens // seq_len
    g = torch.Generator(device="cpu").manual_seed(seed)
    seq = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=g, dtype=torch.long)
    seq = seq.to(device=device)
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def predict_moe_act_mb(cfg: TinyMoEConfig, total_tokens: int, use_amp: bool) -> float:
    """W6 阅读单 §2 理论公式: L * tk_pad_est * (4H + 6I) * (elem_bytes / 2)."""
    tk_est = total_tokens * cfg.top_k + cfg.num_experts * (cfg.block_size // 2)
    elem_bytes = 2 if use_amp else 4
    bytes_per_layer = tk_est * (2 * cfg.hidden_size + 3 * cfg.intermediate_size) * elem_bytes
    return (cfg.n_layers * bytes_per_layer) / (1024 ** 2)


# ==================== TODO 1: 三节点显存账本剖析 ====================
def measure_memory_breakdown(
    model: TinyMoELM,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    use_amp: bool,
    device: torch.device,
) -> dict[str, float]:
    """测量单步训练的 3 个关键显存节点 (单位: MB)"""
    # warmup
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        output, loss, aux_total_loss, stats_ls = model(input_ids, targets)
    loss.backward()
    opt.step()

    opt.zero_grad(set_to_none=True)
    del output, loss, aux_total_loss, stats_ls # warmup的值会增大静态显存
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache() # 清理显存缓存 但是会让step2耗时变长
    mem_static = torch.cuda.memory_allocated(device) / 1024 ** 2

    torch.cuda.reset_peak_memory_stats(device) # 清理历史峰值缓存 为记下来三个阶段做准备
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        output, loss, aux_total_loss, stats_ls = model(input_ids, targets)
    torch.cuda.synchronize(device)
    mem_after_fwd = torch.cuda.memory_allocated(device) / 1024 ** 2

    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    mem_peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    return {
        "static_mb": mem_static, "after_fwd_mb": mem_after_fwd, 
        "act_mb": mem_after_fwd - mem_static, "peak_mb": mem_peak
    }


# ==================== TODO 2: CUDA Event 稳态延迟与分位数 ====================
def measure_step_latency(
    model: TinyMoELM,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    use_amp: bool,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    """用 CUDA Event 测量稳态单步耗时 (含 forward + backward + clip_grad + opt.step)"""
    def run_one_step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            output, loss, aux_total_loss, stats_ls = model(input_ids, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

    for _ in range(warmup):
        run_one_step()

    torch.cuda.synchronize(device)

    # 防止测试循环内event创建或者有其余同步操作干扰 应该先准备好event数组 循环内异步记录 不计算time_ms
    start_event = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_event = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_event[i].record()
        run_one_step()
        end_event[i].record()

    torch.cuda.synchronize(device)
    time_ms = [start.elapsed_time(end) for start, end in zip(start_event, end_event)]

    median_ms = statistics.median(time_ms)
    if iters >= 4:
        q1_ms, _, q3_ms = statistics.quantiles(time_ms, n=4)
    else: 
        q1_ms = q3_ms = median_ms
    iqr_pct = (q3_ms - q1_ms) / median_ms * 100.0
    tok_per_s = input_ids.numel() / (median_ms / 1000.0)

    return {
        "median_ms": median_ms,
        "q1_ms": q1_ms, "q3_ms": q3_ms,
        "iqr_pct": iqr_pct, "tok_per_s": tok_per_s,
    }
# ==================== TODO 3: torch.profiler 结构硬指标与热点拆解 ====================
def profile_structure_and_ops(
    model: TinyMoELM,
    opt: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    use_amp: bool,
    device: torch.device,
) -> dict:
    """用 torch.profiler 抓取 1 个稳态训练步的结构指标 (与共享卡负载无关!) 与 Top 热点表"""
    sche = torch.profiler.schedule(wait=1, warmup=2, active=1, repeat=1)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=sche, record_shapes=True) as prof:
        for _ in range(4): # total steps
            opt.zero_grad(set_to_none=True)

            with record_function("step::forward"):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    output, loss, aux_total_loss, stats_ls = model(input_ids, targets)

            with record_function("step::backward"):
                loss.backward()

            with record_function("step::optim"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            prof.step() # 驱动schedule状态机流转

    avgs = prof.key_averages()

    cuda_kernels = [e for e in avgs if e.device_type == DeviceType.CUDA]
    # cpu_ops = [e for e in avgs if e.device_type == DeviceType.CPU]

    n_cuda_kernels = sum(e.count for e in cuda_kernels
                         if "Memcpy" not in e.key and "Memset" not in e.key)
    # n_d2h_copies = sum([1 if "DtoH" in e.key else 0 for e in avgs])
    # 一次事件可能有多次d2h 每一层都在相同操作执行了一次d2h 
    # e.key = "Memcpy DtoH (Device -> Pageable)"
    # e.count = 6
    n_d2h_copies = sum(e.count for e in cuda_kernels if "DtoH" in e.key)
    n_memset = sum(e.count for e in cuda_kernels if "Memset" in e.key)
    table_str = avgs.table(sort_by="self_cuda_time_total", row_limit=18)

    return {
        "n_cuda_kernels": n_cuda_kernels, "n_d2h_copies": n_d2h_copies,
        "n_memset": n_memset, "table": table_str
    }

# ==================== 驱动入口 (已写好) ====================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=str, default="512,2048,4096,8192")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--intermediate-size", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--num-experts", type=int, default=16)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--norm-topk-prob", action="store_true")
    p.add_argument("--aux-alpha", type=float, default=0.01)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--profile-T", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grouped-mm", action="store_true")
    p.add_argument("--grouped-backend", type=str, default="triton", choices=["triton", "torch"])
    args = p.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = build_config(args, device)
    model = TinyMoELM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"[Bench Config] params={n_params / 1e6:.2f}M L={cfg.n_layers} H={cfg.hidden_size} "
        f"I={cfg.intermediate_size} E={cfg.num_experts} K={cfg.top_k} S={args.seq_len}" 
        f"amp={args.amp} group_mm={cfg.use_grouped_mm} backend={cfg.grouped_mm_backend}"
    )
    print(
        f"{'T':>6} | {'static':>8} | {'act_meas':>8} | {'act_pred':>8} | {'peak':>8} | "
        f"{'med_ms':>8} | {'Q1-Q3':>15} | {'IQR%':>6} | {'tok/s':>9}"
    )
    print("-" * 98)

    t_list = [int(x) for x in args.tokens.split(",") if x.strip()]
    for T in t_list:
        input_ids, targets = make_big_token_batch(T, args.seq_len, cfg.vocab_size, device, args.seed)
        mem = measure_memory_breakdown(model, opt, input_ids, targets, args.amp, device)
        lat = measure_step_latency(model, opt, input_ids, targets, args.amp, args.warmup, args.iters, device)
        pred_mb = predict_moe_act_mb(cfg, T, args.amp)
        print(
            f"{T:6d} | {mem['static_mb']:7.1f}M | {mem['act_mb']:7.1f}M | {pred_mb:7.1f}M | "
            f"{mem['peak_mb']:7.1f}M | {lat['median_ms']:7.2f} | "
            f"{lat['q1_ms']:6.2f}-{lat['q3_ms']:6.2f} | {lat['iqr_pct']:5.1f}% | {lat['tok_per_s']:9.0f}"
        )

    if args.profile_T > 0:
        print(f"\n=== Profiler Breakdown @ T={args.profile_T} ===")
        input_ids, targets = make_big_token_batch(args.profile_T, args.seq_len, cfg.vocab_size, device, args.seed)
        prof_res = profile_structure_and_ops(model, opt, input_ids, targets, args.amp, device)
        print(
            f"[Structure] cuda_kernels={prof_res['n_cuda_kernels']} | "
            f"d2h_copies={prof_res['n_d2h_copies']} | memsets={prof_res['n_memset']}"
        )
        print(prof_res["table"])


if __name__ == "__main__":
    main()