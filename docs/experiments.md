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
