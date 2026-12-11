# AI_infra_2

面向 MoE 训推的重排、确定性合并与分组矩阵乘（Triton）算子优化项目。

## 当前进度（截至 W6，2026-12-11）

- **W1（完成）**：PyTorch 独立参考（`MoEReference` / `ExpertsMLP` / `naive_combine` / `layout_combine`）、手算用例、确定性契约与 vLLM `0.31.0` + `OLMoE-1B-7B-0924` 接入侦察（见 `docs/access.md`、`docs/source_map.md`）。
- **W2–W3（完成）**：全 GPU 零 D2H 数据组织流水线 `build_gpu_layout` / `organize_tokens`（`count` → `scan_align` → `build_perm` → `permute_rows`），`16/64` 对齐与 `block_to_expert` 布局契约（见 `docs/layout_contract.md`）。
- **W4（完成）**：确定性加权合并 kernel（无原子、固定 K 升序 FP32 累加、batch invariance 位级验证）与 4090 首轮优化对比（见 `docs/determinism.md`、`docs/experiments.md`）。
- **W5（完成）**：`combine_backward`、`permute_backward` 及自定义 `CombineFunction` / `PermuteFunction` 接入 PyTorch Autograd，支持选择性求导与 FP32/BF16 对账（见 `docs/backward.md`）。
- **W6（完成）**：
  - 训练 Adapter（`compute_aux_loss`、`TritonMoELayer`、`RefMoELayer`）与 4 层小型 MoE 语言模型 `TinyMoELM`，完成 FP32/BF16 单步对账、连续训练与三源差异归因（见 `docs/training.md` §1–§5）；
  - 三层性能剖析（显存账本 / CUDA Event / Profiler）捕获 PyTorch `torch._grouped_mm` 在 SM86/SM89 上的退化/报错，手写零 D2H、无原子确定性 **Triton Grouped GEMM**（`ops/triton/grouped_gemm.py` 正反向 + Autograd，盘活 W3 `block_to_expert`），在独占 **RTX 4090** 上实现 **1.77× 端到端训练步加速**（`cuda_kernels -74.6%`、`d2h_copies: 4→0`、`aten::mm: 614→38`），并标定大尺寸 `H=1024` 交叉边界（见 `docs/training.md` §6、`docs/experiments.md` §4）。
  - 全仓单元测试：**`348 passed`**。
- **下一步（W7）**：在 `vLLM 0.31.0` + `allenai/OLMoE-1B-7B-0924` 真实推理路径（`MoEPrepareAndFinalizeNoDPEPModular` + `TritonExperts`）中完成窄边界/自定义 Experts 接入与调用验证。

## 环境

```bash
cd /home/hejiarui/AI_infra_2
source .venv/bin/activate
```

- 开发/调试机（A40）：Python `3.12.13` · PyTorch `2.13.0+cu129` · Triton `3.7.1` · vLLM `0.31.0`（见 `docs/env.md`）
- 正式计时独占窗口（RTX 4090）：Python `3.12.3` · PyTorch `2.8.0+cu128` · Triton `3.4.0`

## 目录结构

```text
AI_infra_2/
├── adapters/
│   └── moe_train_layer.py        # compute_aux_loss / TritonMoELayer / GroupedExpertsMLP / RefMoELayer
├── models/
│   └── tiny_moe_lm.py            # TinyMoEConfig / AttentionBlock / TinyMoEBlock / TinyMoELM
├── ops/triton/
│   ├── count.py                  # K1: 专家计数
│   ├── scan_align.py             # K2: 对齐 prefix sum 与 block_to_expert
│   ├── build_perm.py             # K4: GPU 端构建 perm / pos
│   ├── permute.py                # K3: 按 perm 重排行
│   ├── permute_backward.py       # permute 反向（按 K 升序无原子归约）
│   ├── permute_autograd.py       # PermuteFunction
│   ├── pipeline.py               # build_gpu_layout / organize_tokens
│   ├── combine.py                # 确定性加权合并
│   ├── combine_backward.py       # combine 反向（dZp + da）
│   ├── combine_autograd.py       # CombineFunction
│   └── grouped_gemm.py           # Triton Grouped GEMM（fwd/dX 复用 + 无原子 dW + GroupedMMFunction）
├── reference/                    # 独立 PyTorch 数学参考（forward + backward）
├── scripts/
│   ├── train_tiny_moe.py         # W6 L1/L2/L3 训练对账与三源归因脚本
│   ├── bench_train_step.py       # W6 T4 显存/延迟/Profiler 三层剖析脚本
│   └── ...
├── tests/                        # 348 项全仓单元测试
└── docs/
    ├── access.md / source_map.md # W1 vLLM/OLMoE 接入侦察与源码地图
    ├── layout_contract.md        # W3 布局与对齐契约
    ├── determinism.md            # W4 确定性契约与验证
    ├── backward.md               # W5 反向推导与 autograd 记录
    ├── training.md               # W6 训练验证、T4 六阶段演进与 4090 正式实测
    └── experiments.md            # 统一实验台账（W4–W6）
```

## 常用命令

```bash
# 全仓回归测试（348 passed）
.venv/bin/python -m pytest tests/ -q

# W6 训练步三层剖析（Baseline vs Triton Grouped GEMM）
PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp --tokens 512,2048,4096,8192 --block-size 16
PYTHONPATH=. .venv/bin/python scripts/bench_train_step.py --amp --grouped-mm --grouped-backend triton --block-size 64 --tokens 512,2048,4096,8192
```

## 工程约定

- 独立参考实现与被测算子不共用核心索引逻辑，防止同错；
- MoE 数值对账禁用逐元素 `rtol`，使用条件误差界或参考峰值缩放绝对容差；
- 共享卡耗时仅标 `[非正式]`，正式加速比均来自独占窗口正反交错实测，且明确区分算子层与框架层归因及适用边界。
