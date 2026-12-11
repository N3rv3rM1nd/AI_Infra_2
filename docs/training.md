# W6 训练集成与验证记录（`TinyMoELM`）

> 对应计划 **W6（12-06～12-12｜真实训练更新）**，截至 **2026-12-08** 已完成 **T0–T3（Adapter、小型 MoE 模型、L1/L2/L3 完整训练与三源归因验证）**；T4（大 Token 数实现调整与前后 A/B 对照）待补，见 §6。
> 硬件环境：实验室共享 A40（GPU 2，测试期间机器有其他任务运行，延迟数字仅作过程记录、**不作为正式性能依据**；显存字节、loss、梯度与路由一致结论与算力争用无关，可直接入档）。

---

## 1. 模型与固定小任务口径

- **模型**：`models/tiny_moe_lm.py`（`TinyMoELM`，Pre-RMSNorm + Causal SDPA + `TritonMoELayer` / `RefMoELayer` 键名 100% 同构）
- **默认配置**：`vocab=256, max_seq_len=64, n_layers=2, H=128, I=256, n_heads=4, E=8, K=2, block_size=16, norm_topk_prob=False`
- **总参数量**：**1.781M**（FP32 权重 + 梯度 + AdamW `m/v` 静态显存理论约 **28.5 MB**）
- **固定合成小任务**（`scripts/train_tiny_moe.py::make_batch`）：周期拷贝序列（`period=8, S=64, B=8, T_micro=512`）。前 8 个 token 均匀随机（熵 $\ln 256 \approx 5.545$），后 56 个 token 严格拷贝 `t - 8`，理论 CE 损失下界为 $\frac{8}{64}\ln 256 \approx \mathbf{0.693}$。
- **优化器与混精**：`AdamW(lr=3e-3, wd=0.01)`（2D 非 Router/非 Embedding 权重衰减，1D/norm/bias/Router/Embedding `wd=0.0`），线性 warmup + 余弦退火至 `3e-4`，`clip_grad_norm_(1.0)`，支持 `--amp`（`torch.amp.autocast("cuda", dtype=torch.bfloat16)`，Router softmax 与 `aux_loss` 强制 FP32）。

> 短程训练仅用于验证梯度链路、参数更新、显存与差异归因，不据此声称模型语言能力提升。

---

## 2. L1｜单层与整模型单步对账（`triton` vs `ref`）

- `tests/test_moe_train_layer.py`（9 passed）+ `tests/test_tiny_moe_lm.py`（6 passed）：**15 passed in 15.54s**（commit `5e12775`）。
- 覆盖：`compute_aux_loss` 手算核对（均匀 `1.0` / 坍缩 `2.7`）与 `attention_mask` 防 padding 污染；FP32 与 `autocast(bf16)` 单层前反向对账；冻结 Router 验证专家支路 `PermuteFunction` 不断链；因果注意力无未来泄漏；整模型同初始化单步前向/loss/全部参数梯度与 **AdamW 一步更新后权重**全对齐；25 步单批过拟合收敛。

---

## 3. L2｜连续训练、负载均衡消融与 Checkpoint/Resume 观测

### 3.1 150 步 BF16 连续训练（L2-a `aux_alpha=0.01` vs L2-b `aux_alpha=0.0`）

| Step | lr | L2-a `ce` (`α=0.01`) | L2-a `aux` | L2-a `gn(emb/rtr/exp)` | L2-a `load_max` | L2-b `ce` (`α=0.0`) | L2-b `load_max` | Peak Mem |
| ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |
| 0 | `2.00e-4` | 5.6980 | 1.0120 | `0.054 / 0.009 / 0.046` | `[0.159, 0.152]` | 5.6980 | `[0.159, 0.152]` | 50.0 MB |
| 25 | `2.96e-3` | 5.5488 | 1.0110 | `0.052 / 0.017 / 0.060` | `[0.154, 0.156]` | 5.5486 | `[0.162, 0.152]` | 50.6 MB |
| 50 | `2.58e-3` | 5.5131 | 1.0320 | `0.052 / 0.035 / 0.085` | `[0.169, 0.188]` | 5.5136 | `[0.173, 0.181]` | 50.6 MB |
| 75 | `1.88e-3` | 4.6039 | 1.0156 | `0.070 / 0.064 / 0.118` | `[0.165, 0.163]` | 4.5998 | `[0.170, 0.163]` | 50.6 MB |
| 100 | `1.12e-3` | 3.1492 | 1.0314 | `0.079 / 0.135 / 0.160` | `[0.169, 0.174]` | 3.1415 | `[0.161, 0.181]` | 50.6 MB |
| 125 | `5.22e-4` | 2.2449 | 1.0586 | `0.067 / 0.155 / 0.200` | `[0.175, 0.190]` | 2.2263 | `[0.173, 0.174]` | 50.6 MB |
| 149 | `3.00e-4` | **1.6792** | 1.0978 | `0.063 / 0.150 / 0.232` | `[0.146, 0.188]` | **1.6698** | `[0.153, 0.183]` | **50.6 MB** |

三点实测结论：
1. **梯度更新与收敛健康**：`ce_loss` 从 `5.6980`（$\approx \ln 256$）平滑降至 **`1.6792`**（朝下界 `0.693` 收敛）；嵌入、Router、专家三类梯度范数全程活跃有限；
2. **显存账本吻合**：峰值显存 **50.6 MB**（静态 ~28.5 MB + `T=512` 激活与临时缓冲 ~22 MB）；
3. **如实记录消融现象**：在该 150 步均匀分布短程合成任务中，`aux_alpha=0.0` 与 `0.01` 的 `load_max` 均保持在 `[0.146, 0.190]`（绝对均匀为 `0.125`），短程内均未触发专家坍缩，且开启 `aux_alpha=0.01` 对主损失收敛影响极小（`1.6792` vs `1.6698`）。

### 3.2 Checkpoint / Resume 与训练全链路确定性观测（L2-c）

对比 `Straight 0→20`（`--steps 20 --amp`）与 `Split 0→10 + Resume 10→20`（`--steps 20 --stop-at 10` 后 `--resume`）：

- **恢复点对齐**：Step 10 续跑时 `lr=2.17e-3`、`ce=5.6670`、`aux=1.0047`、`gn=(0.052/0.013/0.050)` 与直通运行一致；终点 Step 19 `ce = 5.5971 vs 5.5973`（差 `2e-4`），`save_ckpt / load_ckpt` 状态恢复正常（并提前修复了 `--steps` 与停盘步数耦合导致 LR 曲线偏移的脚本 bug，新增 `--stop-at`）。
- **关键非确定性实测（直接印证计划 §三.2）**：两条独立进程在 **Step 5（尚未存/载 checkpoint 之前！）** 即已出现 `aux=1.0142 vs 1.0143`、`load_max=[0.152, 0.162] vs [0.152, 0.163]`，最终 `max_weight_diff = 1.078e-2`（`model_bitwise=False`）。
  - **原因归因**：① W3 `build_perm` 靠 `tl.atomic_add(rank, 1)` 分配专家段内行号（段内行序未定义）；虽然 `combine`/`permute` 单算子对段内行序免疫，但专家线性层反向 **`dW = dZ^T @ Xp` 沿段内行维求和**，行序变化带来 1 ulp 级 `dW` 差异，经多步更新触发边界 token 的 Top-K 翻转；② 未开启 `torch.use_deterministic_algorithms(True)` 时，`nn.Embedding` 与 SDPA 反向本身含 CUDA 浮点原子累加。
  - **边界结论**：**算子级位级确定性 $\neq$ 完整 MoE 训练轨迹位级一致**；训练轨迹在收敛质量上等价，但不声称全训练逐位一致。

---

## 4. L3｜跨后端 40 步三源归因（`triton` vs `ref`，`B=4, S=32`）

同初始权重（`load_state_dict(..., strict=True)`）、同数据流、同优化器配置，对比 `moe_backend="triton"` 与 `"ref"` 连跑 40 步：

| 精度模式 | Step 0 `\|Δce\|` | Step 0 `\|Δaux\|` | 首次路由分叉步 `first_route_diff_step` | Step 39 `ce_tri / ce_ref` | Step 39 `\|Δce\|` |
| --- | ---: | ---: | :---: | :---: | ---: |
| **FP32** | `4.77e-07` | `0.00e+00` | **`None`（全 40 步 100% 路由一致）** | `5.5400 / 5.5400` | **`0.00e+00`** |
| **AMP BF16** | `5.44e-05` | `2.50e-06` | **Step 1**（`\|Δaux\|` 跳至 `1.27e-04`） | `5.5406 / 5.5413` | **`6.26e-04`** |

三源差异拆分结论：
1. **算子正确性（排除实现 bug）**：FP32 下连续 40 步无任何路由分叉、`\|Δce\| ≤ 4.77e-7`，证明自研 `TritonMoELayer` + `PermuteFunction` + `CombineFunction` 前反向与参数更新语义与独立参考完全一致；
2. **Router 离散切换放大**：切至 AMP BF16 后，Step 0 路由仍 100% 一致（仅 `5.44e-5` 正常 BF16 算子舍入差），到 **Step 1** 该微差首次击穿边界 token 的 Top-K 分界触发专家翻转，使 `\|Δaux\|` 放大 50×、`\|Δce\|` 到 Step 39 温和增长至 `6.26e-4`，两条曲线依然紧贴收敛；
3. **训练随机性**：数据生成由独立 `torch.Generator` 锁死，残余跨次微差定位到上述 §3.2 的段内行序 `dW` 归约与 PyTorch 原生非确定性反向。

---

## 5. 复现命令

```bash
# L1 单层 + 整模型单步对账 (15 passed)
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests/test_moe_train_layer.py tests/test_tiny_moe_lm.py -v

# L2-a / L2-b: 150 步 BF16 连续训练与 aux_alpha=0 消融
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 150 --amp --log-every 25
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 150 --amp --aux-alpha 0.0 --log-every 25

# L2-c: 0->20 直通 vs 0->10->20 续跑对照
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 20 --amp --log-every 5 --save-ckpt /tmp/moe_s20.pt
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 20 --stop-at 10 --amp --log-every 5 --save-ckpt /tmp/moe_p10.pt
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --steps 20 --amp --log-every 5 --resume /tmp/moe_p10.pt --save-ckpt /tmp/moe_r20.pt

# L3: 跨后端 40 步三源归因 (FP32 与 AMP BF16)
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --mode compare --steps 40 --batch-size 4 --seq-len 32 --log-every 5
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/train_tiny_moe.py --mode compare --steps 40 --batch-size 4 --seq-len 32 --amp --log-every 5
```

---

## 6. T4｜大 Token 数剖析与实现调整（2026-12-09 基线实测已完成）

### 6.1 基线配置与显存/延迟实测（`scripts/bench_train_step.py --amp`）

- **配置**：`params=26.56M`（`L=4, H=256, I=512, n_heads=4, E=16, K=4, S=256, block_size=16, amp=True`），硬件：共享 A40 GPU 2（空余 2050 MiB）。
- **口径**：`static / act_meas / peak` 与 profiler 结构计数（`cuda_kernels / d2h_copies / memsets`）**与机器负载无关，可直接入档**；`med_ms / tok/s` 来自共享卡（IQR 21%–36%），标 **`[非正式]`**，正式 A/B 延迟待独占窗口补测。

| `T` | `static` | `act_meas` | `act_pred`（仅 MoE 理论） | `peak` | `med_ms`（非正式） | `Q1–Q3`（非正式） | `IQR%` | `tok/s`（非正式） |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 512 | 320.2M | 109.6M | 34.0M | 523.4M | 136.09 | 117.28–145.83 | 21.0% | 3,762 |
| 2048 | 320.3M | 281.4M | 130.0M | 615.0M | 131.80 | 112.94–159.98 | 35.7% | 15,538 |
| 4096 | 320.3M | 517.3M | 258.0M | 863.9M | 183.90 | 149.47–204.01 | 29.7% | 22,273 |

- **显存账本验证**：`static = 320.3 MB` 命中手算 `12 × 26.56M = 318.7 MB`（误差 `< 0.5%`）；`T=4096` 峰值仅 `863.9 MB`，显存未撞墙。

### 6.2 `@ T=4096` Profiler 结构硬指标与瓶颈定位

- **结构计数**：`cuda_kernels = 2920`、`d2h_copies = 4`、`memsets = 177`
- **CPU vs GPU 失衡**：`Self CPU time total = 321.240 ms` vs `Self CUDA time total = 127.555 ms`（CPU 发射与同步耗时为 GPU 计算的 **2.5×**，处于明显的 **CPU Launch / Sync Bound**）
- **Top 热点归因**：
  1. `aten::mm` 调用 **614 次**（其中 `4 层 × 16 专家 × 3 线性层 × 3 (fwd+dX+dW) = 576` 次，占 94%），是 `2920` 次 kernel launch 的最大来源；
  2. `aten::copy_` 调用 **780 次**、占整步 CPU 总耗时 **38.92%（125.036 ms）**，主要来自 `TritonMoELayer` 中 `for e in range(E)` 循环直接索引 GPU 张量 `layout.offsets[e]` 引发标量同步、`192` 个独立小专家权重逐个 BF16 cast、以及 `torch.cat` 整块拷贝 `Zp`；
  3. `organize_tokens` 内部预先分配清零并执行了一遍被丢弃的 `Xp` + `kernel_permute_rows`，随后 `PermuteFunction` 又重跑第二遍（推高 `memsets=177` 与中间显存）。

### 6.3 全过程优化演进与实测归档（2026-12-09 ~ 12-10，A40 共享卡）

本次 T4 优化严格遵循“Profiler 定位 → 改代码 → 复测定位下一瓶颈”闭环，完整经历了 **5 次递进迭代**：

1. **阶段 1（`build_gpu_layout` + 3D `w_gate_up` + `torch._grouped_mm` 探雷）**：
   - `ops/triton/pipeline.py` 拆出纯元数据 `build_gpu_layout` 消除废弃 `Xp` 分配与双倍 `kernel_permute_rows`；`adapters/moe_train_layer.py` 新增 3D 融合权重 `GroupedExpertsMLP`（`w_gate_up [E, H, 2I]` + `w_down [E, I, H]`）；
   - **关键底层发现**：Profiler 现场捕获 `d2h_copies` 从 `4` 暴涨到 **`24`**（`4层 × 2个_grouped_mm × 3(fwd+dX+dW)`）、`aten::mm` 仍有 `422` 次、`Self CPU` 飙至 `701ms`。独立探针证实 PyTorch 2.13 原生 CUTLASS `_grouped_mm` 仅支持 SM90+，在 SM86(A40)/SM89(4090) 上会静默退化为 C++ 每调用 D2H 同步 + 循环 `aten::mm`。
2. **阶段 2（方案 1：`grouped_mm_backend="torch"`，SM 架构感知分发）**：
   - `SM >= 9.0` 走原生 `_grouped_mm`；`SM < 9.0` 绕开静默退化，每层前向仅 1 次 `offs_cpu`（`d2h_copies: 24 → 4`），反向切片 autograd 0 次 D2H；但 Python `for e` 循环仍将 `silu`（64 次）和 `SliceBackward`（`aten::add_=225`）拆成 16 份，`cuda_kernels` 回升至 `2041`。
3. **阶段 3（方案 2：`ops/triton/grouped_gemm.py` + `grouped_mm_backend="triton"`）**：
   - 正式激活 W3 的 `GpuLayout.block_to_expert` 与 `offsets`，手写 2 个 Compute-bound Triton Kernel + `GroupedMMFunction`：
     - `kernel_grouped_gemm_fwd`：按 `block_to_expert[b_m]` 查专家，通过通用 stride 零拷贝复用计算前向 `Y = X@W[e]` 与反向 `dX = dY@W[e]^T`（FP32 用 `ieee`、BF16 走原生 Tensor Core）；
     - `kernel_grouped_gemm_dw`：`grid=(cdiv(N,BN), cdiv(K,BK), E)`，按 `offsets[e]..offsets[e+1]` 沿 `M` 累加，**零 `atomic_add`、天然位级确定性、空专家严格 0 梯度**。
   - 单算子测试 `tests/test_grouped_gemm.py` **19 passed**（含 `Y/dX/dW` 位级重复性与 Profiler 验证 `d2h=0`）；接入 `TritonMoELayer` 后 5 组前反向与空专家对账全绿（FP32 `5.96e-8 ~ 1.43e-6`，AMP-BF16 `4.84e-4`）。
   - 整步硬指标：`d2h_copies: 4 → 0`、`memsets: 177 → 9 (-94.9%)`、`cuda_kernels: 2920 → 739 (-74.7%)`，瓶颈由 CPU Launch Bound 翻转为 GPU Compute Bound。
4. **阶段 4（Roofline Tile 对齐：`--block-size 16 → 64`）**：
   - `B=16` 下 Profiler 定位 `kernel_grouped_gemm_fwd = 165.98ms`（`7.22ms`/次，占 CUDA 46.3%），因 `BLOCK_M=16` 导致权重矩阵 `B` 被重复读取 4 倍；
   - 零改代码调至 `--block-size 64`（padding 峰值显存仅 `+24M / +1.9%`），`kernel_grouped_gemm_fwd` 降至 **`9.76ms`（`0.424ms`/次，提速 17×）**，`T=8192` 吞吐 `+45.5%`。
5. **阶段 5（`dw` 合并访存修复：`X_m` 行主序加载 + 片上 `tl.trans`）**：
   - `B=64` 下 Profiler 暴露 `kernel_grouped_gemm_dw = 58.01ms`（`3.87ms`/次，占 CUDA 25.5%），根因是跨 `stride_xm` 非合并加载 `X_m_trans`；
   - 改为行主序合并加载 `X_m[BLOCK_M, BLOCK_K]` 再 `tl.trans(X_m)`，`kernel_grouped_gemm_dw` 骤降至 **`2.80ms`（`0.187ms`/次，占 CUDA 1.51%，提速 20.7×）**。

#### 六阶段总对照表（`@ T=4096, L=4, H=256, I=512, E=16, K=4, amp=True`）

> `static / act_meas / peak` 与 `cuda_kernels / d2h_copies / memsets` 为负载无关硬指标；毫秒耗时与 `tok/s` 来自共享 A40，均标 **`[非正式]`**，正式加速比待独占 RTX 4090 窗口补测。

| 指标 | A. Baseline | A2. `_grouped_mm` (SM86退化) | B. 方案1 (`torch` SM8x) | C1. 方案2 (`triton B=16`) | C2. 方案2 (`triton B=64`) | **C3. 方案2终版 (`B=64`+合并`dw`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d2h_copies` | 4 | 24 | 4 | **0** | **0** | **0** |
| `memsets` | 177 | 70 | 86 | **9** | **9** | **9 (-94.9%)** |
| `cuda_kernels` | 2,920 | 956 | 2,041 | 739 | 739 | **736 (-74.8%)** |
| `aten::mm` calls | 614 | 422 | 422 | 退出Top18 | 退出Top18 | **退出Top18** |
| `aten::copy_` calls | 780 | 120 | 292 | 96 | 退出Top18 | **退出Top18** |
| `act_meas / peak` (MB) | 517.3 / 863.9 | 476.4 / 812.7 | 488.5 / 824.8 | 476.4 / 812.7 | 500.7 / 837.0 | **500.7 / 837.0** |
| `T=512` `med_ms` (非正式) | 136.09 | 365.27 | 183.89 | 110.07 | 101.87 | **89.98** |
| `T=4096` `med_ms` / `tok/s` (非正式) | 183.90 / 22.3k | 367.07 / 11.2k | 234.69 / 17.5k | 228.95 / 17.9k | 171.16 / 23.9k | **143.63 / 28.5k** |
| `T=8192` `med_ms` / `peak` (非正式) | — | 369.65 / 1250M | — | 429.07 / 1250M | 294.79 / 1273M | **275.79 / 1273M** |
| `Self CPU / Self CUDA` (ms, 非正式) | 321.2 / 127.6 | 701.0 / 67.7 | 545.4 / 155.3 | 446.6 / 358.6 | 315.8 / 227.1 | **273.9 / 185.7** |
| 独占 RTX 4090 `T=4096` `med_ms` / `tok/s` (正式) | **83.0ms / 49.4k** | **SM89 报错** | **63.9ms / 64.2k (1.30×)** | **47.0ms / 87.1k (1.77×)** | — | **46.9ms / 87.2k (1.77×)** |

### 6.4 独占 RTX 4090 正式交错 A/B/C 实测与大尺寸边界（2026-12-11，commit `1746fb4`）

- **环境与硬件状态**：`NVIDIA GeForce RTX 4090 (24 GB, SM 8.9)` · `Driver 580.105.08` · `Python 3.12.3` · `PyTorch 2.8.0+cu128` · `Triton 3.4.0`；全程独占空载起步（`26°C → 42°C`，SM 频率 `2520–2790 MHz`，功耗 `52–146 W`）。
- **跨版本硬件兼容性探针（Exp 3）**：在 `RTX 4090 (SM89) + PyTorch 2.8` 上调用 `torch._grouped_mm`（BF16/FP32）直接抛出 `RuntimeError: torch._grouped_mm is only supported on CUDA devices with compute capability = 9.0`（对比 A40 SM86 + PyTorch 2.13 的静默 24× D2H 退化），实证按 SM 分发与手写 Triton Grouped GEMM 的工程必要性。

#### 1）主实验：4 层 MoE 两轮正反交错对照（`L=4, H=256, I=512, E=16, K=4, S=256, amp=True`, `warmup=5, iters=20`）

> 顺序：Round 1 `A → B → C1 → C2`（含 `@ T=4096` Profiler），Round 2 逆序 `C2 → C1 → B → A` 防温升/降频漂移；两轮中位数高度一致。

| 配置 | `T=512` `med_ms` (R1/R2) | `T=2048` `med_ms` (R1/R2) | `T=4096` `med_ms` (R1/R2) | `T=8192` `med_ms` (R1/R2) | `T=8192` 吞吐 | 加速比 (`T=4096 / 8192`) | `cuda_kernels` | `d2h` | `aten::mm` | `Self CPU / CUDA` (`@4096`) |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **A. Baseline** (`B=16`) | 82.17 / 80.62 | 80.81 / 80.72 | 83.18 / 82.80 | 81.72 / 82.88 | 99.5k tok/s | 1.00× / 1.00× | 2,560 | 4 | 614 | 218.1 / 12.4 ms |
| **B. 方案 1** (`torch` SM8x, `B=16`) | 65.01 / 72.48 | 72.05 / 72.93 | 62.67 / 65.05 | 65.92 / 70.41 | 120.3k tok/s | **1.30× / 1.21×** | 1,933 | 4 | 422 | 157.0 / 12.1 ms |
| **C1. 方案 2** (`triton`, `B=16`) | 46.57 / 46.22 | 47.12 / 46.71 | 47.13 / 46.92 | 47.53 / 47.12 | 173.1k tok/s | **1.77× / 1.74×** | **649 (-74.6%)** | **0** | **38 (-93.8%)** | 95.9 / 17.2 ms |
| **C2. 方案 2** (`triton`, `B=64`) | 46.83 / 46.32 | 46.83 / 46.41 | 47.04 / 46.85 | 47.60 / 47.08 | **173.1k tok/s** | **1.77× / 1.74×** | **655 (-74.4%)** | **0** | **38 (-93.8%)** | **91.2 / 17.2 ms** |

- **分层归因**：`A → B`（3D 权重融合 + `build_gpu_layout`）贡献 **1.30×**；`B → C`（自研 Triton Grouped GEMM + 0 D2H + 整张量 SwiGLU 消除 16 次 `SliceBackward`）再叠加 **1.36×**，端到端稳定达成 **1.77× 加速**（`Self CPU: 218.1 → 91.2 ms`）。
- **为什么 4090 上 C1 与 C2 整步均约 `47 ms`**：独占 4090 上单算子 `kernel_grouped_gemm_fwd` 确由 `7.61 ms` 降至 `6.55 ms`（`-14%`），但因 `H=256` 模型整步 GPU 计算仅 `17.2 ms`，剩余 `~47 ms` 已受限于 PyTorch Eager 逐算子 Python 调度（`T=512..8192` 曲线仍平直），指向 W9 `CUDA Graph / torch.compile` 方向。

#### 2）大尺寸边界探查（`L=2, H=1024, I=2048, n_heads=8, E=16, K=4, params=211.06M, amp=True`, `IQR = 0.3%–0.7%`）

| `T` | **A. Baseline** (`B=16`) | **B. 方案 1** (`torch` SM8x) | **C2. 方案 2** (`triton B=64`) | C2 vs A | 瓶颈区段与归因 |
| ---: | :---: | :---: | :---: | :---: | --- |
| **1024** | 62.30 ms (`16.4k`) | 63.47 ms (`16.1k`) | **44.99 ms (`22.8k`, IQR 0.3%)** | **1.38×** | **Launch-bound**：Triton 零 D2H + 少发射显著胜出 |
| **2048** | 63.84 ms (`32.1k`) | 65.76 ms (`31.1k`) | **60.76 ms (`33.7k`, IQR 0.7%)** | **1.05×** | **临界交叉点**：Triton 仍小幅领先 |
| **4096** | **62.41 ms (`65.6k`)** | 72.09 ms (`56.8k`) | 95.44 ms (`42.9k`, IQR 0.3%) | **0.65×** | **Compute-bound 反超**：cuBLAS `128×128_stages3`（`aten::mm 10.7ms`）远快于固定小 tile（`64×64×32`）的未调优 Triton GEMM（`fwd 59.7ms + dw 48.6ms`）；而方案 1 因 16 次 `SliceBackward`（`aten::add_ 21.4ms`）慢于 Baseline |

- **明确适用边界（符合主计划 §八.2 与 §九验收）**：当前固定小 tile（`64×64×32`、未做 autotune/L2 swizzle）的 Triton Grouped GEMM 在**中小隐藏维或每专家 token 数 `≤ 512` 的 Launch-bound 区间**具有稳定 `1.05×–1.77×` 端到端收益（且 `d2h_copies=0`）；当进入**大矩阵（`H≥1024, I≥2048`）且每专家 token 数 `≥ 1024` 的强 Compute-bound 区间**时，需引入大 tile（`128×128×64`）autotune 与 L2 swizzling 才能逼近 cuBLAS 算力上限。
