# AI_Infra_2 — Deterministic MoE Triton Kernels, vLLM Integration & Dual-GPU EP/EPLB

> 面向大模型 MoE 训推的**确定性 Triton 融合算子库**、**vLLM 0.31 零侵入推理改造**，以及**双卡 EP=2 四路通信权衡与简化版 EPLB 实验框架**。

![PyTorch](https://img.shields.io/badge/PyTorch-2.13-ee4c2c)
![Triton](https://img.shields.io/badge/Triton-3.7-00a8e8)
![vLLM](https://img.shields.io/badge/vLLM-0.31.0-1b365d)
![Tests](https://img.shields.io/badge/Tests-372%20Unit%20%2B%2020%20EP%3D2%20Passed-2ea44f)
![Hardware](https://img.shields.io/badge/Benchmarked-RTX%204090%20%2F%202x%20RTX%204090-76b900)

---

## Key Results at a Glance

### 1. Single-GPU vLLM 0.31 × `OLMoE-1B-7B`（独占 RTX 4090，BF16，16 层）

> 原始正反交错基准与归因证据见 [`docs/evidence/w8_4090/FINAL_W8_SUMMARY.md`](docs/evidence/w8_4090/FINAL_W8_SUMMARY.md)。

| 场景 / 口径 | Baseline（vLLM 0.31） | Ours（6-Kernel 融合 + 确定性归约） | 对比变化 | 确定性 / 精度 |
| --- | ---: | ---: | ---: | --- |
| **常规 Prefill（BI=0, B4）** | `23,185 tok/s` | **`26,513 tok/s`** | **`+14.36%`** | 单层相对 FP64 精度 `9/9` 优于原生与 HF BF16 |
| **常规 Decode（BI=0, B1 / B8）** | `223.6 / 828.6 tok/s` | `223.0 / 810.3 tok/s` | `-0.27% / -2.21%` | 贴近 4090 显存带宽墙，基本持平 |
| **批不变 Decode（BI=1, B1）** | `148.0 tok/s` | **`182.6 tok/s`** | **`+23.37%`** | `512/512` token 严格 **`0.0`** 跨批漂移（断点 CUDA Graph） |
| **批不变 Decode（BI=1, B8）** | `448.7 tok/s` | **`667.9 tok/s`** | **`+48.85%`** | `512/512` token 严格 **`0.0`** 跨批漂移 |
| **7B 训推一致性（16 层 512 位置）** | 常规均值 `\|Δlogp\| = 0.0179` | 同源 MoE **`0.0150`** | **`-16.11%`** | 单层同源 `9/9` 严格 **`0.0`**；残余由非 MoE 层主导 |

*诚实边界：BI=1 模式下非 MoE 层（Attention / Linear）仍带来 18%–19% 整机吞吐税，BI Prefill 与官方持平（`-1.54%`）。*

### 2. Dual-GPU EP=2 四路通信权衡与 EPLB（独占 2× RTX 4090 PCIe PHB，OLMoE 规格 `E=64, K=8, H=2048, I=1024`）

> 硬件独立 NCCL `all_to_all_single` 实测单向跨卡带宽 **`9.34 GB/s`**（`algbw 18.67 GB/s`）；完整 JSON 证据见 [`docs/evidence/w9_ep2/bench_ep2_4090.json`](docs/evidence/w9_ep2/bench_ep2_4090.json)。

| 通信范式（`T=4096/rank`, `2T=8192`） | 跨卡字节 / 卡 | `meta` | `dispatch` | `compute` | `combine` | **总延迟** | vs `slot` | 与单卡 / 迁移一致性 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Route A (`slot`)**：槽位级变长 A2A | `127.6 MiB` | `0.57 ms` | `7.60 ms` | `3.54 ms` | `7.56 ms` | `19.28 ms` | `1.00×` | **`0.0` 逐比特一致** |
| **Route B (`dedup`)**：Per-Rank Token 去重 | **`79.9 MiB` (-37.3%)** | `1.00 ms` | **`2.10 ms` (3.61×)** | `3.54 ms` | `7.57 ms` | **`14.18 ms`** | **`1.36×`** | **`0.0` 逐比特一致**（含 8 冗余副本） |
| **Route C (`prereduce`)**：去重 + 远端预归约 | `31.9 MiB` (-75.0%) | `1.10 ms` | `2.10 ms` | `3.55 ms` | `3.96 ms` | `10.71 ms` | `1.80×` | `36.1%` BF16 比特翻转 |
| **Route D (`ag_rs`)**：复现 vLLM `AG+RS` | `32.0 MiB` (-74.9%) | **`0.02 ms`** | `2.18 ms` | `3.63 ms` | `3.42 ms` | **`9.26 ms`** | **`2.08×`** | `36.1%` BF16 比特翻转 |

- **EPLB 偏斜负载均衡（OLMoE `K=8` Zipf `alpha=1.2`, `T=2048`）**：双卡负载不均度由 **`1.72× → 1.00×`**（拉平 5× 慢卡计算长尾），端到端延迟 **`9.13 → 7.66 ms`（`1.19×`，`dedup` 且开 8 副本仍 `0.0` 一致）**、**`6.51 → 4.88 ms`（`1.33×`，`ag_rs`）**；在极端单热（`K=2`）场景证实纯 LPT 卡死 `1.38×`（零收益），加 8 冗余副本破界至 **`1.04×`** 反超 **`1.06×`**。
- **训练步前反向（`T=512`, BF16）**：`Route B (dedup)` 凭 Dispatch 前反向双向 4× 压缩将单步由 `6.91` 降至 **`5.97 ms`（`1.16×`）**。
- *诚实边界：EP=2 为独立 PyTorch/NCCL 实验框架（未接入 vLLM 多卡引擎）；PCIe 带宽墙下通信占比 62%–78%，定位为显存受限场景的跨卡扩展与策略定量对比。*

---

## Architecture & Dataflow

### Single-GPU 6-Kernel Deterministic MoE Pipeline（接入 vLLM 0.31）

```text
x [T, H], topk_ids [T, K], topk_weights [T, K]
  │
  ├─► StaticLayoutWorkspace (3 Kernels, 0 memset / 0 D2H / 0 H2D)
  │     K1: count + aligned prefix-sum (1 CTA, compact bound min(E, T*K))
  │     K2: block_to_expert + padded perm fill
  │     K3: build perm & pos (with vLLM topk_ids == -1 sentinel guard)
  │
  ├─► K4: Fused Indirect-Gather Grouped GEMM1 + Dual-Tile FP32 SwiGLU
  │     • Reads x directly via perm (eliminates Xp HBM round-trip)
  │     • Computes gate/up dual tiles in FP32 registers (eliminates gate_up [M_cap, 2I] HBM round-trip)
  │     • Fixed BLOCK_K=64 (Batch-Invariant) + 2D L2 Swizzling + Adaptive BLOCK_M
  │
  ├─► K5: Grouped GEMM2 (Fixed BLOCK_K=64 + 2D L2 Swizzling)
  │
  └─► K6: Deterministic Weighted Combine (No atomics, fixed k=0..K-1 FP32 accumulation)
        └─► Zero-invasive reversible Hook into vLLM 0.31 ModularFusedMoE (fast / full, CUDA Graph safe)
```

### Dual-GPU EP=2 Four-Way Comm & EPLB Prototype

```text
logical_topk_ids [T, K]
  │  (Optional EPLB offline plan: Greedy Hot-Expert Replication + LPT Balanced Packing)
  ├─► remap_logical_to_physical (GPU zero-loop tok_idx % logcnt) ──► physical_topk_ids [T, K]
  │
  ├─► Route A (slot)      : Slot A2A ──► Local 6-Kernel MoE ──► Slot A2A ──► Deterministic Combine (0.0 parity)
  ├─► Route B (dedup)     : Per-Rank Token Dedup A2A (-75% Dispatch) ──► Local MoE ──► Slot A2A + Combine (0.0 parity)
  ├─► Route C (prereduce) : Per-Rank Token Dedup A2A ──► Local MoE ──► Remote FP32 Pre-Reduce + Dedup A2A (36.1% flip)
  └─► Route D (ag_rs)     : AllGather (0 meta D2H) ──► Local Mask + MoE ──► ReduceScatter (vLLM baseline, 36.1% flip)
```

---

## Core Design Decisions & Trade-offs

1. **零批不变税（Zero Batch-Invariance Tax）**：官方 `VLLM_BATCH_INVARIANT=1` 锁死极小分块导致 MoE 单层掉速 65%–72%。本实现将**归约维固定为 `BLOCK_K=64`**（保证张量核累加序与 batch size 无关），同时让**并行维 `BLOCK_M` 随负载自适应分档**，配合无原子固定 `k=0..K-1` FP32 归约，在严格 `0.0` 跨批漂移下释放大块并行度。
2. **PTX/IR 驱动的 6-Kernel 融合**：通过查看 Triton 编译期寄存器与 IR，定位到 `: int` 标量类型注解阻断了常量特化与 `cp.async` 多级流水线（引发 `regs=255` 溢出）；修复后溢出归零，再通过间接 Gather + Dual-Tile FP32 SwiGLU（`BI = BN/2` 控制寄存器预算）直接省去 `Xp` 与 `gate_up` 两趟共计 **268 MB**（`T=2048`）激活 HBM 往返。
3. **多卡带宽与确定性的帕累托权衡**：四阶段拆解表明，在 `EP=2` 下 `AG+RS` 较去重预归约快 `1.45 ms`，其中 `1.08 ms` 来自零变长元数据 A2A / `.tolist()` 同步，但 `AG+RS` 跨卡流量 $O(EP\cdot T)$ 随卡数线性膨胀且与预归约一样触发 `36.1%` BF16 比特翻转；在 RL 训推一致与跨卡迁移零漂移约束下，**`Route B (dedup)` 是唯一帕累托最优**（`T=512` 跨过 `+0.48 ms` 元数据拐点后全面反超 `slot`）。
4. **EPLB 迁移与冗余副本边界**：多热点 Zipf 负载下纯 LPT 迁移即可将不均度压至 `1.00×`（零显存增量）；但面对单个专家承载超 `1/EP` 流量的单热场景，纯 LPT 触及理论下界（`1.38×`），必须通过热专家冗余复制（权重显存 `+12.5%`）跨卡分摊，且训练反向需按 `phy2log` 将物理副本梯度 `all_reduce` 合并回逻辑专家。

---

## Repository Layout

```text
AI_Infra_2/
├── ops/triton/                 # 核心 Triton 算子（零 D2H 静态 Layout、融合 SwiGLU Grouped GEMM、确定性 Combine 及 Autograd 反向）
│   ├── pipeline.py             # StaticLayoutWorkspace + 3-Kernel build_gpu_layout_fast
│   ├── grouped_gemm.py         # kernel_grouped_gemm_fwd / kernel_grouped_gemm_swiglu / kernel_grouped_gemm_dw
│   ├── combine.py              # 无原子确定性加权归约（combine_tokens_v2 / combine_contiguous）
│   └── ...                     # permute / scan_align / build_perm / autograd bridges
├── adapters/
│   ├── vllm_moe_adapter.py     # vLLM 0.31.0 零侵入可逆 Hook（fast / full 双路径，支持 CUDA Graph）
│   ├── ep_moe_layer.py         # 双卡 EP=2 MoE 层（统一支持 slot / dedup / prereduce / ag_rs 四路与训推双路径）
│   └── moe_train_layer.py      # 单卡训练 Adapter 与辅助负载均衡损失
├── distributed/
│   ├── ep_comm.py              # Route A: 变长 NCCL All-to-All 自动求导原语（空卡零死锁）
│   ├── ep_comm_dedup.py        # Route B/C: GPU 向量化 Per-Rank Token 去重 Dispatch 与远端预归约 Combine
│   └── eplb.py                 # 简化版 EPLB（热专家冗余复制 + LPT 均衡装箱 + GPU 轮询重映射）
├── reference/                  # 独立 PyTorch 数学参考（与被测算子不共用索引逻辑，防同错）
├── scripts/                    # 端到端验证与基准脚本（verify_vllm_olmoe.py, bench_w8_inference.py, bench_ep2.py 等）
├── tests/                      # 372 项单卡回归测试 + 4 套 20 项双卡分布式测试
└── docs/
    ├── experiments.md          # 完整分阶段实验台账与硬件口径记录
    ├── vllm_integration.md     # vLLM 0.31 接入架构、CUDA Graph / 零拷贝排错与 7B 实测
    ├── layout_contract.md      # GPU 布局对齐、确定性与反向推导契约
    └── evidence/
        ├── w8_4090/            # RTX 4090 × OLMoE-1B-7B 终榜与训推一致性原始 JSON
        └── w9_ep2/             # 2× RTX 4090 EP=2 四路通信与 EPLB 原始 JSON
```

---

## Quickstart & Reproducibility

### Prerequisites

- Python `3.12+` · PyTorch `2.8+`（测试于 `2.13.0`）· Triton `3.4+`（测试于 `3.7.1`）· NVIDIA Ampere / Ada GPU（Compute Capability ≥ 8.0）
- 端到端推理验证需 `vllm==0.31.0` 及 `allenai/OLMoE-1B-7B-0924`；双卡 EP=2 与 EPLB 测试仅依赖 PyTorch + Triton + NCCL。

```bash
git clone https://github.com/N3rv3rM1nd/AI_Infra_2.git
cd AI_Infra_2
```

### 1. Single-GPU Unit & Numerical Parity Tests（372 passed）

```bash
PYTHONPATH=. pytest tests/ -q
```

### 2. Dual-GPU EP=2 & EPLB Tests（20 passed，含空卡零死锁、迁移 `0.0` 一致、副本梯度合并）

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. torchrun --master_addr=127.0.0.1 --nproc_per_node=2 tests/test_ep_comm.py
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. torchrun --master_addr=127.0.0.1 --nproc_per_node=2 tests/test_ep_moe_layer.py
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. torchrun --master_addr=127.0.0.1 --nproc_per_node=2 tests/test_ep_comm_dedup.py
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. torchrun --master_addr=127.0.0.1 --nproc_per_node=2 tests/test_eplb.py
```

### 3. Reproducible Benchmarks

```bash
# 单卡 vLLM 0.31 × OLMoE-1B-7B 端到端三路验证（CUDA Graph）
VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=. python scripts/verify_vllm_olmoe.py --all --no-enforce-eager

# 双卡 EP=2 四路通信权衡 + EPLB 完整基准（Exp 0–3）
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. torchrun --master_addr=127.0.0.1 --nproc_per_node=2 \
    scripts/bench_ep2.py --out docs/evidence/w9_ep2/bench_ep2_4090.json
```

---

## Documentation & Evidence Index

| 文档 / 证据 | 内容 |
| --- | --- |
| [`docs/evidence/w8_4090/FINAL_W8_SUMMARY.md`](docs/evidence/w8_4090/FINAL_W8_SUMMARY.md) | 独占 RTX 4090 × `OLMoE-1B-7B` 五路两轮正反交错终榜与训推一致性完整报告 |
| [`docs/evidence/w9_ep2/bench_ep2_4090.json`](docs/evidence/w9_ep2/bench_ep2_4090.json) | 独占 2× RTX 4090 NCCL 带宽、四路通信四阶段拆解、EPLB 与训练步原始 JSON |
| [`docs/experiments.md`](docs/experiments.md) | 全周期实验台账（算子演化、端到端吞吐、训推归因、双卡 EP/EPLB） |
| [`docs/vllm_integration.md`](docs/vllm_integration.md) | vLLM 0.31 双路径零侵入接入、D2H/H2D 清零与 CUDA Graph 排错记录 |
| [`docs/layout_contract.md`](docs/layout_contract.md) · [`docs/determinism.md`](docs/determinism.md) · [`docs/backward.md`](docs/backward.md) | 布局对齐契约、批不变确定性判据与 Autograd 反向推导 |
