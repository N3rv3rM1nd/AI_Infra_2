# AI_infra_2

面向 MoE 训推的重排、确定性合并与分组矩阵乘（Triton）算子优化项目。

## 当前进度（截至 W9，2026-12-26）

- **W1（完成）**：PyTorch 独立参考（`MoEReference` / `ExpertsMLP` / `naive_combine` / `layout_combine`）、手算用例、确定性契约与 vLLM `0.31.0` + `OLMoE-1B-7B-0924` 接入侦察（见 `docs/access.md`、`docs/source_map.md`）。
- **W2–W3（完成）**：全 GPU 零 D2H 数据组织流水线 `build_gpu_layout` / `organize_tokens`（`count` → `scan_align` → `build_perm` → `permute_rows`），`16/64` 对齐与 `block_to_expert` 布局契约（见 `docs/layout_contract.md`）。
- **W4（完成）**：确定性加权合并 kernel（无原子、固定 K 升序 FP32 累加、batch invariance 位级验证）与 4090 首轮优化对比（见 `docs/determinism.md`、`docs/experiments.md`）。
- **W5（完成）**：`combine_backward`、`permute_backward` 及自定义 `CombineFunction` / `PermuteFunction` 接入 PyTorch Autograd，支持选择性求导与 FP32/BF16 对账（见 `docs/backward.md`）。
- **W6（完成）**：
  - 训练 Adapter（`compute_aux_loss`、`TritonMoELayer`、`RefMoELayer`）与 4 层小型 MoE 语言模型 `TinyMoELM`，完成 FP32/BF16 单步对账、连续训练与三源差异归因（见 `docs/training.md` §1–§5）；
  - 手写零 D2H、无原子确定性 **Triton Grouped GEMM**（`ops/triton/grouped_gemm.py` 正反向 + Autograd，盘活 W3 `block_to_expert`），在独占 **RTX 4090** 上实现 **1.77× 端到端训练步加速**（`cuda_kernels -74.6%`、`d2h_copies: 4→0`、`aten::mm: 614→38`），并标定大尺寸 `H=1024` 交叉边界（见 `docs/training.md` §6、`docs/experiments.md` §4）。
- **W7（完成）**：
  - 零侵入接入 **`vLLM 0.31.0` × `allenai/OLMoE-1B-7B-0924`（7B，16 层，E=64, K=8）**，同一套可逆双模块 Hook 同时支持 **路径 A2（`mode="fast"`：`DeterministicCombineTritonExperts`）** 与 **路径 B（`mode="full"`：`CustomFullTritonExperts` 全链路自研重排 + 分组 GEMM + 确定性合并 + Ping-Pong Workspace）**；
  - 完成热路径 `d2h=0 / h2d=0 / memsets=0` 清零与 vLLM `topk_ids=-1` 哨兵契约适配，打通 `enforce_eager=True` 与 **`enforce_eager=False`（`torch.compile + CUDA Graph` 原地 Decode 重放）** 三路端到端验证，`fast` 与 `full` 全程位级一致（`72/72 tokens`, `max_lp_diff = 0.000e+00`），并彻底结案 W1 `16 vs 12` 悬念（见 `docs/vllm_integration.md`、`docs/access.md`）；
  - 全仓单元测试：**`372 passed`**。
- **W8（完成）**：
  - 完成推理路径三阶段核心优化（`16 → 8 → 6` kernel/层）：① 紧致上界 `min(E, T*K)` + 零 `memset` 静态 3-Kernel Layout（`StaticLayoutWorkspace`，`FillFunctor 7→0`）；② 移除 Triton `: int` 标量类型注解恢复 `const_1 / div16` 特化与 `cp.async` 多级流水线（`regs=255 spill → 0`）、统一归约维 `BLOCK_K=64`（保 Batch Invariance）+ 2D L2 Swizzling + 自适应并行维 `BLOCK_M=16/32/64/128`；③ 融合间接 Gather 与 Dual-Tile 纯 FP32 SwiGLU（`kernel_grouped_gemm_swiglu`，消除 `Xp` 与 `gate_up` 两趟大激活 HBM 往返）；
  - 独占 **RTX 4090（SM89）× `OLMoE-1B-7B-0924`（BF16, 16 层）** 五路 × 两轮正反交错终榜（`docs/evidence/w8_4090/FINAL_W8_SUMMARY.md`）：
    - **`BI=0`（常规）**：`early_full` Decode 打平 `vanilla`（`B1 -0.27%` / `B8 -2.21%`），**Prefill 反超 `+14.36%`**（`26,513 vs 23,185 tok/s`），单层相对 FP64 精度 `9/9` 优于 `vanilla` 与 `HF BF16`；
    - **`BI=1`（`VLLM_BATCH_INVARIANT=1` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`）**：`512/512` 响应 token 严格 `0.0` 跨批零漂移下，**Decode B1 反超官方 BI `+23.37%`、B8 反超 `+48.85%`**（`182.6 / 667.9` vs `148.0 / 448.7 tok/s`），BI Prefill 基本持平（`-1.54%`，含慢样本不剔除）；
    - **7B 训推一致性对照**：单层同源 `9/9` 严格 `0.0`；全 16 层 512 位置双侧同源较常规降低均值 `|Δlogp| -16.11%`、`|r-1| -15.94%`、KL `-6.98%`，并通过 Attention 对照（仅换 `sdpa/eager` 均值 `0.0195`）与跨层路由翻转（`4.70%`）定量给出边界归因（见 `docs/experiments.md` §5、`docs/vllm_integration.md` §4.4）；
  - 全仓单元测试：**`372 passed`**。
- **W9（完成）**：
  - 手写同机双卡 **EP=2 变长 NCCL All-to-All 自动求导原语**（`distributed/ep_comm.py`）、**Per-Rank Token 去重 Dispatch 与远端预归约 Combine**（`distributed/ep_comm_dedup.py`）、**简化版 EPLB**（`distributed/eplb.py`：热专家冗余副本贪心 + LPT 均衡装箱 + 确定性轮询重映射）及支持四路通信（`slot / dedup / prereduce / ag_rs`）的 **EP MoE 层**（`adapters/ep_moe_layer.py`，复用 W8 融合 Triton 算子与可导反向），全部 20 项双卡测试通过（含空卡零死锁、跨卡梯度归约、冗余副本训练梯度合并）；
  - 独占 **2× RTX 4090（同 NUMA `PHB`，NCCL 单向实测 `9.34 GB/s`）× OLMoE 真实规格（`E=64, K=8, H=2048, I=1024`, BF16）** 完整实测（`docs/evidence/w9_ep2/bench_ep2_4090.json`）：
    - **四路通信权衡（含 vLLM `AG+RS` 基线）**：`Route B (dedup)` 在 `T=4096` 将跨卡流量降 `-37.3%`（Dispatch 单阶段 **`3.61×`**，总耗时 **`1.36×`**，拐点精确落在 `T=512`）且保持与单卡及 EPLB 迁移 **`0.0` 逐比特一致**；`Route C (prereduce)` 与 `Route D (ag_rs)` 均省 `-75.0%` 流量（`T=4096` 提速 `1.80× / 2.08×`，`ag_rs` 零元数据 D2H 省 `1.08 ms`），但均付出 **`36.1%` BF16 比特翻转**代价；
    - **EPLB 偏斜负载均衡**：OLMoE `K=8` Zipf（`alpha=1.2`）将双卡负载不均度从 `1.72×` 压至 **`1.00×`**，`T=2048` 端到端提速 **`1.19× (dedup, 0.0 一致) / 1.27× (prereduce) / 1.33× (ag_rs)`**；单极热专家（`K=2`）下纯 LPT 卡死 `1.38×`（`1.00×` 零收益），加 8 冗余副本压至 `1.04×` 反超纯 LPT `1.06×`（仍 `0.0` 一致）；
    - **训练前反向**：`T=512` 下 `Route B (dedup)` 凭 Dispatch 前反向双向 4× 压缩较 `Route A (slot)` 提速 **`1.16×`**（`6.91 → 5.97 ms`）（见 `docs/experiments.md` §6）。
- **下一步（W10）**：全仓复现校验、总报告与面试材料收口。

## 环境

```bash
cd /home/hejiarui/AI_infra_2
source .venv/bin/activate
```

- 开发/调试机（A40）：Python `3.12.13` · PyTorch `2.13.0+cu129` · Triton `3.7.1` · vLLM `0.31.0`（见 `docs/env.md`）
- 正式计时独占窗口（RTX 4090）：W4/W6 为 PyTorch `2.8.0+cu128` · Triton `3.4.0`；W8 为 PyTorch `2.13.0+cu130` · Triton `3.7.1` · vLLM `0.31.0`

## 目录结构

```text
AI_infra_2/
├── adapters/
│   ├── moe_train_layer.py        # W6: compute_aux_loss / TritonMoELayer / GroupedExpertsMLP / RefMoELayer
│   └── vllm_moe_adapter.py       # W7: vLLM 0.31.0 双路径零侵入 Adapter（fast / full）
├── models/
│   └── tiny_moe_lm.py            # TinyMoEConfig / AttentionBlock / TinyMoEBlock / TinyMoELM
├── ops/triton/
│   ├── count.py                  # K1: 专家计数（含 -1 哨兵守卫）
│   ├── scan_align.py             # K2: 对齐 prefix sum 与 block_to_expert
│   ├── build_perm.py             # K4: GPU 端构建 perm / pos（含 -1 哨兵守卫）
│   ├── permute.py                # K3: 按 perm 重排行（支持零 H2D tk_pad_tensor 直通）
│   ├── permute_backward.py       # permute 反向（按 K 升序无原子归约）
│   ├── permute_autograd.py       # PermuteFunction
│   ├── pipeline.py               # build_gpu_layout / organize_tokens
│   ├── combine.py                # 确定性加权合并（combine_tokens_v2 + combine_contiguous）
│   ├── combine_backward.py       # combine 反向（dZp + da）
│   ├── combine_autograd.py       # CombineFunction
│   └── grouped_gemm.py           # Triton Grouped GEMM（fwd/dX 复用 + 无原子 dW + GroupedMMFunction）
├── reference/                    # 独立 PyTorch 数学参考（forward + backward）
├── scripts/
│   ├── train_tiny_moe.py         # W6 L1/L2/L3 训练对账与三源归因脚本
│   ├── bench_train_step.py       # W6 T4 显存/延迟/Profiler 三层剖析脚本
│   ├── verify_vllm_olmoe.py      # W7 真实 7B OLMoE 三路 Eager / CUDA Graph 端到端验证脚本
│   └── ...
├── tests/                        # 372 项全仓单元测试
└── docs/
    ├── access.md / source_map.md # W1 vLLM/OLMoE 接入侦察、源码地图与 W7 悬念结案
    ├── layout_contract.md        # W3 布局与对齐契约
    ├── determinism.md            # W4 确定性契约与验证
    ├── backward.md               # W5 反向推导与 autograd 记录
    ├── training.md               # W6 训练验证、T4 六阶段演进与 4090 正式实测
    ├── vllm_integration.md       # W7 vLLM 0.31.0 双路径接入、零拷贝/CUDA Graph 排错与三路实测
    ├── experiments.md            # 统一实验台账（W4–W6）
    └── evidence/                 # W7 Eager / Compiled 三路验证 JSON 原始产物
```

## 常用命令

```bash
# 全仓回归测试（372 passed）
.venv/bin/python -m pytest tests/ -q

# W6 训练步三层剖析（Baseline vs Triton Grouped GEMM）
PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp --tokens 512,2048,4096,8192 --block-size 16
PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp --grouped-mm --grouped-backend triton --block-size 64 --tokens 512,2048,4096,8192

# W7 真实 7B OLMoE 三路端到端验证（Eager / torch.compile + CUDA Graph）
PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --all --enforce-eager --out-json docs/evidence/w7_olmoe_3way_eager.json
VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --all --no-enforce-eager --out-json docs/evidence/w7_olmoe_3way_compiled.json
```

## 工程约定

- 独立参考实现与被测算子不共用核心索引逻辑，防止同错；
- MoE 数值对账禁用逐元素 `rtol`，使用条件误差界或参考峰值缩放绝对容差；
- 共享卡耗时仅标 `[非正式]`，正式加速比均来自独占窗口正反交错实测，且明确区分算子层与框架层归因及适用边界。
