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

## 6. T4｜大 Token 数（`T = 2048 / 4096 / 8192`）剖析与实现调整（待补）

- 待写 `scripts/bench_train_step.py`：测 `mem_static / mem_after_fwd / mem_peak` 与 5 段耗时拆分；
- 依据实测挑 1 个头号瓶颈（如 `layout.offsets` `2E` 次同步 + `torch.cat` 拷贝，或专家选择性 `checkpoint`）完成实现调整，并在独占窗口补齐改动前后延迟与吞吐 A/B 对照落账。

