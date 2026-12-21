# 实验记录（按计划 §八.3 的固定字段）

> 计划 §八.3 要求每次实验按固定字段落账，且"每轮实验回答一个实现决策"。
> 本文件是**唯一的实验台账**：一行一个 run，延迟数字必须来自独占窗口；共享机/争用窗口的
> 记录标 `非正式`，不得用于结论。配套证据在 `docs/evidence/`，口径详见
> `docs/determinism.md` §15.9–§15.10。

## 1. 字段定义

| 字段 | 含义 / 取值规范 |
| --- | --- |
| `run_id` | `W<周>-E<序号>`，不复用 |
| `commit` | 测量时 `git rev-parse --short HEAD` |
| `hardware` | 卡型 + SM 数 + L2；多卡写拓扑 |
| `backend` | torch / triton 版本；换版本必须记，否则 codegen 不同 |
| `mode` | `kernel-only`（预分配输出）/ `api`（`Y=None`）/ `非正式` |
| `T / H / E / K` | token 数 / 隐维 / 专家数 / 激活专家数 |
| `dtype` | `Zb16/a32/acc32` 表示槽输出 bf16、权重 fp32、累加 fp32 |
| `accumulation` | 归约顺序与位置：`j-asc/1-prog/fp32` = K 升序、单 program、fp32 |
| `routing_pattern` | 路由构造：`unif-rnd top8`（每 token 均匀随机取 K 个）/ `skew` |
| `deterministic_config` | 确定性来源：无原子 / 无树形归约 / `tl.static_range` |
| `workspace` | 除输入输出外的临时张量字节；`0` 表示无 |
| `latency` | 中位数 + Q1–Q3（µs），并注明轮数；禁用 max−min 冒充 IQR |
| `error` | 与 oracle（float64 精确和）的最大绝对差；注明 ulp 折算 |
| `repeatability` | 逐轮 `IQR/median` 与样本数；位级重复运行结论 |
| `workload_id` | 形状+负载的短标识，用于跨 run 对齐 |
| `cost` | 该 run 的租卡 GPU×小时与费用 |

## 2. 台账

| run_id | commit | hardware | backend | mode | T | H | E | K | dtype | accumulation | routing_pattern | deterministic_config | workspace | latency µs (Q1–Q3) | error | repeatability | workload_id | cost |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| W4-E001 | `5e13c5e` | 4090 24G / 128 SM / L2 72 MB | triton 3.7.1, torch 2.6.0+cu124 | kernel-only | 8192 | 2048 | 64 | 8 | Zb16/a32/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 无原子/无树归约/static_range | 0 | **327.7** (327.7–327.9) | 3.09e-2（\|v\|≈3 处 1 ulp） | IQR/med 0.1%，n=7 | `pf-8192x2048-K8` | `__` |
| W4-E002 | `5e13c5e` | 同上 | 同上 | kernel-only | 8192 | 2048 | 64 | 8 | Zb16/a32/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 同上 | 0 | **327.9** (327.9–327.9) | 与 v1 **位级相等** | IQR/med 0.0%，n=7 | 同上 | `__` |
| W4-E003 | `5e13c5e` | 同上 | 同上 | kernel-only | 8192 | 2048 | 64 | 8 | Zb16/a32/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 同上 | 0 | 345.0 (345.0–345.4)，探索点 `bt32/bh64/w8`（smem=0） | 与 v1 位级相等 | IQR/med 0.1%，n=7 | 同上 | `__` |
| W4-E004 | `5e13c5e` | 同上 | 同上 | kernel-only / api | 8 | 2048 | 64 | 8 | Zb16/a32/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 同上 | 0 | **77.1 / api 92.2**（IQR 2.0%，n=3） | 与 oracle 一致量级 | IQR/med 2.0%，n=3 | `dec-8x2048-K8` | `__` |
| W4-E005 | `5e13c5e` | 同上 | 同上 | kernel-only / api | 8 | 2048 | 64 | 8 | Zb16/a32/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 同上 | 0 | 82.5 / api 98.1（IQR 1.2%，n=3） | 与 v1 位级相等 | IQR/med 1.2%，n=3 | 同上 | `__` |
| W4-E006 | `3e1dde9` | A40 48G / 84 SM / L2 6 MB | triton 3.7.0, torch（实验机） | kernel-only，**非正式** | 8192 | 2048 | 64 | 8 | Zb16/a16/acc32 | j-asc/1-prog/fp32 | unif-rnd top8 | 同上 | 0 | 563–1175（**争用窗口，不入档**） | — | 多轮不复现，见 §15.9.4 | `pf-8192x2048-K8` | 共享机 ¥0 |
| W4-E007 | `a225349` | 4090 / 实验机 | 同上 | **待测**（`--no-timing` 已跑） | 8192 | 2048 | 64 | 8 | Zb16/a32/acc32 | 见 §3 | unif-rnd top8 | — | 见 §3 | **待空闲窗口** | — | — | `cmp-4way` | `__` |
| W5-E001 | 87aaa20 | A40 / 实验机 | triton 3.7.1, torch 2.13.0+cu129 | kernel-only，**画像**（不计时） | 8192 | 2048 | 64 | 8 | Zb16/a32/acc32 | H 升序分块 + 块内树形；dZp 无归约 | unif-rnd top8 | 无原子（pos 双射）/ da 单 program | dZp 268 MB 输出 + da 256 KB | **未取得**（四卡 39–100% 占用） | 3.09e-2（\|v\|≈3 处 1 ulp，同 forward） | `dZp`/`da` 连跑 5 次位级相等 | `bwd-8192x2048-K8` | 共享机 ¥0 |
| W5-E002 | 同上 | A40 / 实验机 | 同上 | kernel-only，**画像**（`need_da=False`） | 8192 | 2048 | 64 | 8 | Zb16/a32 | — | unif-rnd top8 | 同上 + `NEED_DA=False` 特化 | 仅 dZp 268 MB + da 占位 | **未取得** | 与 E001 的 dZp 位级相等 | 同上 | `bwd-8192x2048-K8` | 共享机 ¥0 |
| W6-E001 | `1746fb4` | 4090 24G / 128 SM / L2 72 MB | triton 3.4.0, torch 2.8.0+cu128 | train-step（A. Baseline `B=16`） | 4096 | 256 | 16 | 4 | AMP-BF16 / fp32 master | router fp32 + combine fp32 + cuBLAS `for e` | synthetic 4L LM (`I=512`) | combine 确定性；训练全链路非位级 | peak 888.0 MB (`kernels=2560, d2h=4`) | **83,180 / R2 82,800** (81.55–84.16 ms, n=20) | 见 `docs/training.md` §2–§3 | IQR/med 3.1%，两轮一致 | `train-4L-4096x256-E16K4` | `__` |
| W6-E002 | `1746fb4` | 同上 | 同上 | train-step（B. 方案1 `torch` SM8x `B=16`） | 4096 | 256 | 16 | 4 | AMP-BF16 / fp32 master | 3D `w_gate_up` + SM8x 切片 | 同上 | 同上 | peak 857.5 MB (`kernels=1933, d2h=4`) | **62,670 / R2 65,050** (56.75–71.30 ms, **1.30×**) | 与 Ref 对账通过 | IQR/med 14–23%，n=20 | 同上 | `__` |
| W6-E003 | `1746fb4` | 同上 | 同上 | train-step（C1. 方案2 Triton `B=16`） | 4096 | 256 | 16 | 4 | AMP-BF16 / fp32 master | 自研 Triton Grouped GEMM (`tl.dot` fp32 acc) | 同上 | `fwd/dX/dW` 无原子位级确定 | peak 848.7 MB (`kernels=649, d2h=0`) | **47,130 / R2 46,920** (46.43–47.85 ms, **1.77×**) | FP32 `1e-7`, BF16 `4.8e-4` | IQR/med 3.0%，两轮差 <0.5% | 同上 | `__` |
| W6-E004 | `1746fb4` | 同上 | 同上 | train-step（C2. 方案2 Triton `B=64`） | 4096 | 256 | 16 | 4 | AMP-BF16 / fp32 master | 同上 + `BLOCK_M=64` + 合并访存 `dw` | 同上 | 同上 | peak 872.0 MB (`kernels=655, d2h=0`) | **47,040 / R2 46,850** (46.61–47.43 ms, **1.77×**) | 同上 | IQR/med 1.7%，两轮差 <0.5% | 同上 | `__` |
| W6-E005 | `1746fb4` | 同上 | 同上 | train-step（大尺寸 Launch-bound：`C2` vs `A`） | 1024 | 1024 | 16 | 4 | AMP-BF16 / fp32 master | 自研 Triton Grouped GEMM (`B=64`) | synthetic 2L LM (`I=2048`) | 同上 | peak 4043.0 MB (`d2h=0`) | **44,990** (44.96–45.10 ms) vs A 62,300 (**1.38×**) | 同上 | IQR/med 0.3%，n=15 | `train-2L-1024x1024-E16K4` | `__` |
| W6-E006 | `1746fb4` | 同上 | 同上 | train-step（大尺寸 Compute-bound 边界：`C2` vs `A`） | 4096 | 1024 | 16 | 4 | AMP-BF16 / fp32 master | 固定小 tile `64×64×32` vs cuBLAS `128×128` | synthetic 2L LM (`I=2048`) | 同上 | peak 4046.0 MB (`kernels=797, d2h=0`) | **95,440** (95.31–95.59 ms) vs A 62,410 (**0.65×**) | 同上 | IQR/med 0.3%，n=15 | `train-2L-4096x1024-E16K4` | `__` |

> `cost` 一栏由本人填（租卡平台账单为准）。
> W5-E001/E002 是 backward 的**画像**记录（编译期事实），延迟未取得——实验室四张 A40 长期 39–100% 占用；下界与补测条件见 `docs/backward.md` §4/§7。

## 3. 四路组件对照（计划 §八.2）

`scripts/compare_impls.py`。**延迟列待空闲窗口**（用户要求：没空闲资源不测，否则不准），
下面只放与负载无关的三列 —— 它们可复现，且已经能说明问题。

| 实现 | kernel 数 | 额外中间张量 | max\|vs oracle\| | 与 v1 位级 |
| --- | ---: | ---: | ---: | --- |
| PyTorch `gather` | **40** | 288 MiB（`[T,K,H]`） | 3.09e-2 | False（同 max 差，见下） |
| 上游 `vllm._custom_ops.moe_sum` | **1** | 288 MiB（输入需已加权） | 4.35e-2 | False |
| 本项目 v1 | **1** | **0** | 3.09e-2 | — |
| 本项目 v2 | **1** | **0** | 3.09e-2 | True |

三条可入档的结论：

1. **kernel 数 40 → 1**：PyTorch 的 `Zp[pos] * a[...,None]` 再 `sum(1)` 会被拆成索引、
   广播乘、归约等 40 次 launch；我们的实现一次 launch 完成。这条不依赖计时，可直接引用。
2. **中间张量为 0**：上游两路都必须先 materialize `[T,K,H]`（288 MiB）才能归约；我们的
   接口直接吃 `pos` + `Zp`，没有这一步。**注意：这不是"算法更优"，是接口不同**
   （vLLM 的 `moe_sum` 输入是已加权的槽输出），比较时必须写明口径。
3. **误差都在 1 ulp 量级**：`gather` 与 v1 的 max 差相同（3.09e-2，\|v\|≈3 处 bf16 的 1 ulp）
   但位级不同 —— 说明是**部分元素**在 1 ulp 上不同，不是系统性偏差；`moe_sum` 为 4.35e-2
   （约 1.4 ulp），略大但同量级。

**口径限制**：`moe_sum` 只是"隔离的上游归约实现"，不含 vLLM 的 permute/prepare 等前置步骤；
本表不代表整条 vLLM 路径的性能。

## 4. W6 训练步三档归因与大尺寸边界（计划 §八.2）

完整分析与六阶段共享 A40 演化日志见 `docs/training.md` §6；独占 RTX 4090（`1746fb4`，两轮正反交错）三项核心结论：

1. **分层归因（`L=4, H=256, I=512, E=16, K=4, T=4096/8192`）**：
   - `A → B`（`build_gpu_layout` 去重 + 3D `w_gate_up` 融合 + SM8x 绕开退化）：**`1.30×`**（`83.0 → 63.9 ms`）；
   - `B → C`（自研 Compute-bound Triton Grouped GEMM + 零 D2H + 整张量 SwiGLU）：**再叠加 `1.36×`**，端到端稳定 **`1.77×`**（`46.9 ms`，`T=8192` 吞吐 `99.5k → 173.1k tok/s`），`cuda_kernels` `2560 → 649`（`-74.6%`），`d2h_copies` `4 → 0`，`aten::mm` `614 → 38`（`-93.8%`）。
2. **硬件跨版本兼容性实证**：PyTorch `torch._grouped_mm` 仅支持 SM90+；在 `RTX 4090 (SM89) + PyTorch 2.8` 直接报错，在 `A40 (SM86) + PyTorch 2.13` 静默退化为每次前反向 D2H（`d2h: 4→24`）+ 循环 `aten::mm`。
3. **适用边界（`L=2, H=1024, I=2048, IQR=0.3%`）**：每专家 `≤ 512` token 的 Launch-bound 区间自研 Triton 占优（`T=1024` **`1.38×`**，`T=2048` **`1.05×`**）；当每专家 `≥ 1024` token 进入强 Compute-bound 区间（`T=4096`），未做 `128×128` autotune / L2 swizzle 的固定小 tile Triton GEMM（`95.44 ms`）被 cuBLAS `128×128_stages3`（`62.41 ms`）反超（`0.65×`）。

## 5. W8 推理全链路优化、7B 端到端基准与训推一致性（独占 RTX 4090）

完整证据归档见 `docs/evidence/w8_4090/`（含 `FINAL_W8_SUMMARY.md`、`final_l3_interleaved.json`、`train_infer_consistency.json`、`w8_v0_l1_l2_4090.json`、`w8_v0_l3_4090.json`）。硬件与环境：单卡独占 RTX 4090（24 GB, SM89, Driver `580.196.07`），`PyTorch 2.13.0+cu130`、`Triton 3.7.1`、`vLLM 0.31.0`、`allenai/OLMoE-1B-7B-0924`（BF16, 16 层, `E=64, K=8, H=2048, I=1024`）。

### 5.1 三阶段算子演化（L2 单层 Cold L2 + CUDA Graph，单位 `us`）

| 阶段 | Kernel 数/层 | `T=1` CG | `T=8` CG | `T=512` CG | `T=2048` CG | 关键改因 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v0` 基线 | `16` | `563.2` | `1854.5` | `6073.3` | `21,852.2` | 7 次 `FillFunctor` + `max_blocks` 虚胖 7.6× + `: int` 注解压制 `cp.async` 致 `regs=255` spill |
| `v1`（第 1 关） | `8` | `301.6` | `1845.2` | `6064.6` | `21,840.4` | 紧致 `min(E, T*K)` + 零 `memset` 静态 3-Kernel Layout（`T=1 -46.5%`） |
| `split`（第 2 关） | `7~8` | `166.4` | `709.6` | `1108.5` | `1,936.9` | 删 `: int` 恢复 `cp.async`（`spills=0`）+ 固定 `BK=64` + 2D Swizzle + 自适应 `BM=16/32/64/128` |
| **`early`（第 3 关）** | **`6`** | **`162.8`** | **`702.5`** | **`1085.4`** | **`1,815.0`** | 融合间接 Gather + Dual-Tile 纯 FP32 SwiGLU（`BI=BN/2` 零溢出，砍 `268 MB` 激活 HBM 往返） |
| `vanilla` (`BI=0`) | `5~6` | `161.8` | `685.1` | `1066.0` | `1,879.0` | vLLM 原生 `fused_moe_kernel`（未融 SwiGLU） |
| `vanilla_bi` (`BI=1`) | `5~6` | `266.2` | `1176.1` | `1740.8` | `1,995.3` | 官方开启 `VLLM_BATCH_INVARIANT=1` 后小 batch 掉速 65%~72% |

### 5.2 7B 端到端 L3 五路 × 两轮正反交错终榜（`tok/s`，`steady_iters=5`, `decode_tokens=128`, 禁前缀缓存）

| 模式 | BI | Decode B1 | Decode B8 | Prefill B4 | 较 `vanilla` | 较 `vanilla_bi` | `B1 vs B8` Drift |
| --- | :---: | ---: | ---: | ---: | --- | --- | ---: |
| `vanilla` | 0 | `223.59` | `828.58` | `23,184.62` | `+0.00% / +0.00% / +0.00%` | `+51.03% / +84.65% / +13.53%` | `0.00433` |
| `fast` | 0 | `225.35` | `821.74` | `23,620.51` | `+0.79% / -0.83% / +1.88%` | `+52.22% / +83.12% / +15.67%` | `0.05187` |
| **`early_full`** | **0** | **`222.97`** | **`810.29`** | **`26,513.24`** | **`-0.27% / -2.21% / +14.36%`** | `+50.61% / +80.57% / +29.83%` | `0.03167` |
| `vanilla_bi` | 1 | `148.04` | `448.74` | `20,420.96` | `-33.79% / -45.84% / -11.92%` | `+0.00% / +0.00% / +0.00%` | **`0.0`** |
| **`early_full_bi`** | **1** | **`182.64`** | **`667.93`** | `20,107.13` | `-18.31% / -19.39% / -13.27%` | **`+23.37% / +48.85% / -1.54%`** | **`0.0`** |

- **Amdahl 自洽**：`early_full_bi` vs `vanilla_bi` 在 `T=1`（L2 `1.635×` → L3 `1.234×`, 等效 `f=48.8%`）、`T=8`（L2 `1.674×` → L3 `1.489×`, 等效 `f=81.5%`）；全部 10 次 Profile 核验无回退（6 自研核 × 16 层）。
- **边界声明**：BI 进程须在 Python `import vllm` 前同时设置 `VLLM_BATCH_INVARIANT=1` 与 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（确保 `attention_in_graph=0`，16 breaks）；`early_full_bi` Prefill 第二轮保留两次 `>100 ms` 慢样本，**不宣称 BI Prefill 提速**。

### 5.3 7B 真实权重训推一致性（A1 单层 + A2 全 16 层 512 响应位置）

- **A1 单层（Layer 0/8/15 × `T=1, 32, 512`，固定路由）**：同源专家（HF 调自研 vs vLLM `early_full`）**`9/9` 格严格逐比特 `0.0`**；相对 FP64 真值的相对 L2，自研在 **`9/9` 格同时优于 `vLLM vanilla` 和 `HF BF16`**。
- **A2 全 16 层（8 条 rollout × 64 响应 token = 512 位置，全 50,304 词表 FP64 KL）**：
  - 推理侧 `B1 vs B8`：`vanilla_bi` 与 `early_full_bi` 均 **`512/512` 严格 `0.0`**；
  - 跨框架对齐（`常规` → `双侧同源`）：均值 `|Δlogp|` `0.01790 → 0.01502`（**`-16.11%`**），均值 `|r-1|` `0.01781 → 0.01497`（**`-15.94%`**），均值 KL `0.000866 → 0.000806 nat`（**`-6.98%`**），`|r-1|>5%` 位置 `50 → 35`（`9.77% → 6.84%`），但尾部出现 `1/512`（`0.195%`）超 `20%`；
  - **归因对照**：仅在 HF 内部把 Attention 从 `sdpa` 换为 `eager`，均值 `|Δlogp|` 即达 **`0.01951`**（`0.586% > 20%`，大于整个跨框架差距）；仅换 MoE 经 16 层传播导致 **`385/8192`（`4.700%`）Top-8 专家集合翻转**。结论：单层同源可做到 `0.0` 并显著压低整模平均偏移，但全模型零误差受限于非 MoE 层（Attention/RMSNorm/Linear/Router BF16 cast）经 Top-K 离散路由放大。
