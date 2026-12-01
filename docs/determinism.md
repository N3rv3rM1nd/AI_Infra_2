# 确定性契约与测试规范（MoE 重排与加权合并）

> 状态：W1 规范草案；forward fixture 与 layout 测试已落地，W4/W5 补确定性测试、backward 与 baseline 实测。
> 范围：单 GPU、MoE token 重排与加权合并子路径；不把本文描述为完整 DeepInfer 移植，也不从合并算子推出完整模型或训练轨迹一致。

## 1. 一句话契约

在固定硬件、驱动、软件栈、dtype、输入、逻辑 slot 映射、归约树和确定性配置下：

> 对相同的每-token 专家输出 `z`、路由权重 `a` 和逻辑映射，重复运行、改变 batch 同伴、改变 token 行顺序、改变物理分组顺序后，恢复 token 对应关系，**合并输出位级相同**。

这是**算子级**承诺，不是完整模型/训练承诺。

## 2. 三层一致性

| 层级 | 比较对象 | 判据 | 本项目要求 |
| --- | --- | --- | --- |
| 数值正确性 | 独立高精度参考 / 自动微分 | 误差在容差内 | 硬性要求 |
| 算子级重复性与 batch invariance | 固定 `z/a/逻辑映射` 的合并输出 | bitwise | 确定性模式硬性要求 |
| 完整模型 / 训练一致性 | 整模型输出、loss、梯度、训练轨迹 | 观察并单独报告 | 不由合并算子直接推出 |

三层必须分开报告。`allclose` 通过、固定 seed、相同生成文本，都不能单独证明后两层。

## 3. 规范顺序与布局

### 3.1 逻辑 slot 顺序

对 token `t`：

```text
yₜ = Σⱼ₌₀ᴷ⁻¹ aₜⱼ · zₜⱼ
```

- `j = 0..K-1` 是 router 返回的 top-k slot 顺序。
- 物理布局按 `(expert, token, slot)` 分组，但**物理行号 `p` 不决定归约顺序**。
- `perm[p] = (t, j)` 描述物理行 p 对应的逻辑 token/slot。
- `inv[t][j] = p` 是逻辑 slot 到物理行的查找。
- combine 必须按 `j=0..K-1` 循环，用 `inv[t][j]` 找 `p`；不能按 `p` 升序累加。

### 3.2 为什么不能用物理顺序

物理布局会随专家负载、batch 同伴、token 行顺序变化。按 `p` 累加会让同一 token 的加法顺序随布局变化，破坏 batch invariance。  
`K=2` 时交换两个加数不改变 FP 结果，所以手算 fixture 看不出这个问题；`K≥3` 才容易暴露。

## 4. 归约树与 dtype

- 明确输入 dtype、累加 dtype、输出 dtype。推荐：BF16 输入 → FP32 累加 → 输出 cast 回 BF16。
- 固定每个 token 的归约树/加法顺序/累加精度。
- autotune 可以改 tile/block/`num_warps`/`num_stages`，但**不能暗中改变归约树或累加 dtype**。
- 若某个配置改变了归约树，它只能作为 `deterministic=False` 的性能模式，不能算确定性模式。
- 换配置后必须重新跑确定性测试并记录配置。

## 5. Forward：gather vs scatter/atomic

确定性模式优先：

```text
for t:
    for j in 0..K-1:
        p = inv[t][j]
        y[t] += a[t][j] * z_perm[p]
```

原因：

- 一个 token 的 K 次加法由同一个执行单元按固定 `j` 顺序完成。
- 不需要跨线程 atomic 竞争同一个 `y[t]`。
- 物理布局只影响 `inv[t][j]` 指向哪一行，不影响加法顺序。

`scatter_add` / `index_add_` / atomic 路径：

- 数学上可以正确，但重复索引下的加法顺序由 GPU 线程/warp/block 调度和 atomic 争用决定。
- 不是按“物理地址顺序”遍历；目标地址相同，冲突更新的串行化顺序没有保证。
- 只能作为 `deterministic=False` 的快速路径或对照路径，不能作为确定性承诺的实现。

### 5.1 K=2 的局限

对有限值，`a₀z₀ + a₁z₁` 与 `a₁z₁ + a₀z₀` 在 IEEE 浮点下相同，所以 `K=2` 只能验证：

- slot 对应关系
- 权重语义（不重新归一化）
- 物理布局恢复

不能验证归约顺序敏感性。要暴露非结合性，至少 `K≥3`，并使用能产生舍入差异的值，例如：

```text
c0 = 1e16, c1 = -1e16, c2 = 1

(c0 + c1) + c2 = 1
c0 + (c1 + c2) = 0
```

## 6. Backward

### 6.1 公式

- `∂L/∂zₜⱼ = aₜⱼ · ∂L/∂yₜ`
- `∂L/∂aₜⱼ = ⟨∂L/∂yₜ, zₜⱼ⟩`
- 对 `xₜ` 的梯度：各专家输入梯度按 token 汇总，即 gather 的反向 scatter-add
- 对专家参数的梯度：按专家汇总所有分配到该专家的 token 贡献

### 6.2 正确性是硬要求

- 与独立高精度参考或 PyTorch autograd 对齐，报告误差与容差依据。
- 固定路由测试与包含 Router 的测试分开。
- 覆盖只需要部分输入梯度的情况。
- 逻辑 slot 映射必须与 forward 一致。
- top-k 切换点不能当普通可微点。
- 明确保存哪些张量、重算哪些量。`∂L/∂a` 需要 `z`；保存 `z` 的代价约为 `T·K·H·b_z`，要单独记账。

### 6.3 重复性单独报告

- 重复运行，对 `∂L/∂X`、`∂L/∂a`、专家参数梯度分别 bitwise 比较。
- 梯度归约顺序/累加 dtype 与 forward 不同，不能假设 forward 确定就自动覆盖 backward。
- `index_add_`/`scatter_add_`/atomic 梯度累加是常见不确定性来源。
- 如果声称梯度的 batch invariance 或 token 行重排不变，要单独测。
- **Backward 正确性是硬性要求，重复性单独报告；不从 backward 重复性推出完整训练轨迹一致。**

## 7. Padding、workspace、mask

### 7.1 Padding

- padding 行不是有效 token，不能计入 `counts`、不能参与 `offsets`、不能参与 combine、不能污染有效输出。
- mask/valid length 必须正确。
- 检测：把 padding 填成 NaN；如果有效 token 输出出现 NaN，说明读到了 padding。
- padding 让 `T_phys` 变大时，kernel 的 tile/归约树不能因此改变；否则即使 mask 正确，bit 也可能变。

### 7.2 Workspace

- 复用 workspace 前必须完全覆盖或明确初始化。
- 异步执行下，kernel 未完成前不能复用/释放；需要 stream 顺序或 event 保护。
- 检测：
  - 用 canary/哨兵值填充 workspace；如果输出随哨兵变化，说明读到了旧数据。
  - 先跑大请求，再跑小请求；比较小请求与单独运行的结果。
  - 重复同一请求，bitwise 比较。
  - 有条件时用 `compute-sanitizer` 检查未初始化读。

### 7.3 Mask

- 无效 slot 不参与 counts、不参与 combine、不产生越界读写。
- mask 错误可能表现为 NaN、错误 offset、或输出依赖上一个请求。

### 7.4 空专家

`counts[e] == 0` 时：

- `offsets[e] == offsets[e+1]`
- 物理行数为 0
- host 侧 skip，不启动 0 block 的 grid
- 不做 `1 / counts[e]`；需要归一化时先判断 `counts[e] > 0`
- 不用 `-inf` 当 counts 除零的补丁；`0 * -inf` 会产生 NaN

## 8. 确定性测试协议

所有测试先固定：硬件、驱动、软件版本、kernel 实现、dtype、累加策略、确定性配置、归约树。

### 8.1 重复运行

| 项 | 内容 |
| --- | --- |
| 固定 | 输入、shape、配置、调用路径 |
| 改变 | 无 |
| 比较 | 输出 bitwise |
| 目的 | 同输入同配置可重复 |

### 8.2 Batch 同伴改变

| 项 | 内容 |
| --- | --- |
| 固定 | 目标 token 的 `z/a/expert_ids` 和逻辑 slot 映射 |
| 改变 | 同伴 token 的数量、路由、专家负载、`T` |
| 恢复 | 按 token ID 对齐，不按物理行号 |
| 比较 | 目标 token 的 `y[t]` bitwise |
| 有效性 | 断言 `counts/offsets/perm/inv` 确实变化，否则测试可能没覆盖到 |

### 8.3 Token 行重排

| 项 | 内容 |
| --- | --- |
| 重排 | `expert_ids`、`routing_weights`、`expert_outputs`（或 `X`）、`expected_y` 一起移动 |
| 不手动搬 | `idx/slot_idx/perm/inv` 从重排后的输入重新构造 |
| 恢复 | 用 token permutation 的逆 `inv_token`，不是 layout 的 `inv[t][j]` |
| 比较 | 恢复后 bitwise |
| 预期 | `counts/offsets` 不变；`perm/inv` 改变 |

### 8.4 物理分组顺序改变

| 项 | 内容 |
| --- | --- |
| 固定 | 每个 token 的 `z/a/expert_ids` |
| 改变 | 专家内部 token 顺序（如升序 → 降序） |
| 预期 | `counts/offsets` 不变；`perm/inv` 改变；`y` bitwise 不变 |
| 若 y 改变 | 说明实现可能在按 `p` 顺序累加，或 `inv` 映射有 bug |

### 8.5 K≥3 顺序敏感用例

| 项 | 内容 |
| --- | --- |
| 目的 | 暴露浮点非结合性 |
| 数据 | 至少 3 个贡献，量级差足够大，如 `1e16, -1e16, 1` |
| 比较 | 两种归约顺序/树的结果；记录 bit 与数值 |
| 结论 | K=2 不能证明顺序敏感；K≥3 才有效 |

### 8.6 Padding / workspace / 空专家

- padding 填 NaN，确认有效输出不含 NaN。
- workspace 填 canary，大请求→小请求，比较输出。
- 空专家 `counts=0`，确认 `offsets` 相等、0 行、skip、不除零。

### 8.7 Backward

- 正确性：对高精度/autograd 参考。
- 重复性：重复运行，梯度 bitwise。
- batch/行重排：如果声称，单独测梯度。
- 固定路由与 Router 参与梯度分开。

## 9. 报告口径

### 9.1 数值正确性 vs 确定性

- 数值正确性：对高精度参考，用 `allclose`，报告 `rtol/atol` 与依据。
- 确定性：用 `torch.equal` 或 bit pattern 比较，要求位级一致。
- `allclose` 通过不能证明重复运行 bitwise 一致；1 ULP 差异可能通过容差，但 bit 已不同。

### 9.2 不能单独作为证据的东西

- 固定 seed：只控制随机数，不控制归约顺序/atomic 调度。
- `temperature=0`：只影响采样，不影响算子算术顺序。
- 多次生成相同文本：可能是模型鲁棒，不是位级一致证明。
- `allclose`：容差内即可通过，不能替代 bitwise。

### 9.3 Baseline 测量

替换现有 PyTorch/vLLM 路径前，先测 baseline：

- 不能因为代码里有 `index_add_`/`scatter_add_` 就假设它一定不确定。
- 用同样的重复、batch 同伴、行重排、物理分组测试。
- 如果 baseline 已经 bitwise 一致：如实报告，比较性能、workspace、功能覆盖、接入证据；不要声称“修复了不确定性”。
- 不要制造弱基线：不要关掉 baseline 的融合 kernel、降 dtype、强制同步来显得自己快。
- 保留原版、优化版、上游基线三份，同机同窗口对照。

## 10. 模式与承诺

建议实现双模式：

| 模式 | 承诺 |
| --- | --- |
| `deterministic=True` | 满足本契约；gather + 固定归约树；bitwise 可验证 |
| `deterministic=False` | 正确性对参考；允许 atomic/split-K/autotune；不承诺 bitwise 或 batch invariance |

两种模式都要做数值正确性测试；只有 deterministic 模式做位级契约测试。性能对比必须同机同窗口，记录配置。

## 11. 记录字段

```text
run_id / commit / hardware / backend / mode / T / H / E / K / dtype /
accumulation / routing_pattern / deterministic_config / workspace /
latency / error / repeatability / workload_id / cost
```

每次实验只回答一个决策：保留哪个方案、改哪里、适用条件是什么。  
位级差异不要标成“性能波动”；性能差异落在噪声内才标“未分辨”。

## 12. 待补实验（W4/W5）

- [ ] `K≥3` 顺序敏感 fixture，验证两种归约树。
- [ ] `tests/test_determinism.py`：重复、batch 同伴、token 行重排、物理分组顺序。
- [ ] Padding NaN + workspace canary 测试。
- [ ] 空专家 skip / 0 行 / 不除零测试。
- [ ] Baseline 的 PyTorch/vLLM 路径实测；记录是否已确定。
- [ ] Backward 正确性与重复性测试（W5）。
- [ ] `deterministic=True/False` 双模式的性能/workspace 对照（W4）。
- [ ] 记录实际结果后再更新本文结论，不提前声称。

## 13. 常见误区

| 误区 | 纠正 |
| --- | --- |
| `perm` 是归约顺序 | `perm` 是物理布局；归约按 `j`，用 `inv[t][j]` 查物理行 |
| `scatter_add` 按地址顺序累加 | CUDA 重复索引走 atomic，顺序由调度/争用决定 |
| K=2 能证明顺序敏感 | 不能；有限值两数加法可交换，需 K≥3 + 舍入差异 |
| 固定 seed 就确定 | seed 不控制归约树/atomic 调度 |
| `allclose` 通过就确定 | 容差会掩盖 1 ULP 差异；确定性要 bitwise |
| baseline 一定不确定 | 必须实测；可能已经一致 |
| padding 可以影响有效 token | 不允许；影响说明 mask/counts/reduction tree 有问题 |
| 空专家可以除以 0 或用 -inf | 不允许；skip，不除零，不用 -inf 污染 |
| forward 确定 → 训练也确定 | 不能；Router/top-k/GEMM/backward/optimizer 等独立影响 |

## 14. 与 DeepInfer 的关系

- 参考 DeepInfer 的 batch-invariant / deterministic 方向与测试方法。
- 本项目只覆盖 MoE token 重排与合并子问题，不声称完整 DeepInfer 移植。
- DeepInfer 的公开实现面向 SM100/Ascend 950；本项目在 A40/4090 + vLLM/OLMoE 上做适配与代价测量。
- 不把“确定性”描述为 DeepInfer 的原创发明；prior art 包括 Thinking Machines 的 batch-invariant 讨论与确定性归约实践。

## 15. W4 落地：规范实现、阈值与 scatter 实测

> 本节记录 2026-11-23 的落地决定与实测数字，后续 kernel 一律以此为准。

### 15.1 三个实现的分工

| 函数 | 位置 | 角色 |
| --- | --- | --- |
| `combine_gather` | `reference/combine_det.py` | **规范实现**，kernel 与它比位级 |
| `combine_scatter` | 同上 | 对照实验，只用于证明 scatter 类归约不可依赖，禁入生产 |
| `combine_oracle` | 同上 | 数值参照，float64 累加，只比误差不比位级 |

三者输入口径一致：`Zp[tk_pad, H]`、`pos[T, K]`、`a[T, K]`，输出 `Y[T, H]`。

### 15.2 规范顺序常量

```text
J_ORDER       = 0..K-1 升序
ACCUM_DTYPE   = float32        输入 bf16/fp16 时也用它
POLICY        = 每个 token 的 K 项在同一 program 内累加, 不跨 program, 不用原子
OUTPUT_DTYPE  = 与输入一致
SCOPE         = 单 GPU, 单次 forward; 不含 backward, 不含跨架构
```

### 15.3 误差阈值

推导：K 项 float32 累加，误差量级 `K · eps · max|部分和|`，`eps_fp32 = 2^-24 ≈ 6e-8`，
`eps_bf16 = 2^-8 ≈ 3.9e-3`。

| 输出 dtype | 理论量级 | 实测 max\|gather − oracle\| | kernel 实测 vs oracle | 采用阈值 |
| --- | --- | --- | --- | --- |
| float32 | K·6e-8 ≈ 5e-7 | 4.5e-07 | 2.6e-07 | `1e-5` |
| bfloat16 | 几倍 eps ≈ 1e-2 | 6.8e-03 | 1.3e-02 | `2e-2` |

注意：

- bf16 的阈值比 fp32 宽三个数量级，**不要跨 dtype 复用同一个阈值**；
- bf16 的阈值从 1e-2 上调到 2e-2：`gather vs oracle` 那次的 6.8e-3 只是一组采样
  （`T=32,K=4,H=8`），换成 `T=37,H=45` 与 `T=128,H=256` 后 kernel 与 oracle 的最大差是
  1.3e-2。**阈值必须按样本最大值再乘余量，不能按单点定**；
- 实测条件：`Zp ~ N(0,1)`，`a ~ U(0,1)`，K=4。

#### 15.3.1 输入尺度与抵消对阈值的影响（2026-11-25 实测）

配置：`T=128, H=256, tk_pad=T*K`，`Zp ~ N(0,1)`，`a = 10 ** randn`（跨约 6 个数量级）。

| K | dtype | max\|ref\| | err vs oracle | 全局相对误差 | **逐元素相对误差最大** | **逐元素 cond 最大** | err vs gather |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | bf16 | 1.70e3 | 3.63 | 2.14e-3 | 3.87e-3 | 5.2e4 | 2.98e-8 |
| 3 | fp32 | 1.70e3 | 1.24e-4 | 7.30e-8 | **5.16e-4** | **7.0e4** | 6.10e-5 |
| 8 | bf16 | 9.40e3 | 28.5 | 3.03e-3 | 3.89e-3 | 1.1e4 | 0 |
| 8 | fp32 | 9.38e3 | 7.56e-4 | 8.05e-8 | **1.71e-3** | **6.8e4** | 9.77e-4 |

四条结论：

1. **误差随 `|ref|` 线性缩放。** 同一份代码在输出 ≈1 时绝对误差 `1e-7` 量级，在输出 `1e4` 时
   `1e-3` 量级，两者都正确。**绝对阈值不能跨数据集复用**，任何阈值都要标注适用的输入尺度。
2. **全局相对误差会骗人。** `max|diff| / max|ref|` 只有 `7e-8`（fp32），但**逐元素**相对误差
   可达 `1.7e-3`：分母取最大元素，掩盖了“和接近 0”的那些元素。因此
   `allclose(rtol=1e-6, atol=0)` 会在抵消元素上失败，即使实现完全正确。
3. **抵消是真实存在的。** token 级 `cond = Σ|项|/|Σ|` 只有 1.8~2.4，但**逐元素** `cond` 可达
   `7e4`。用 `|Σ|` 作分母的任何判据（rtol、逐元素 ulp 界）都会在此时失效。
4. **正确判据是 `Σ|项|` 加权。** 由三个不等式推出：

   ```text
   单步: |fl(x+y) - (x+y)| <= eps*|x+y| <= eps*Σ|项|
   K步:  总误差 <= K*eps32*Σ|项|
   cast: |cast(v) - v| <= eps_out*|v| <= eps_out*Σ|项|
   → bound = (K*eps32 + eps_out) * Σ_j |a_tj * z_tj|
   ```

   实测：8 组配置（K∈{3,8} × {fp32,bf16} × {vs gather, vs oracle}）**覆盖率 100%**，
   `max_ratio ≤ 0.99`，因此实现里取 `margin = 4` 倍。

据此的阈值口径：

| 场景 | 判据 | 取值 |
| --- | --- | --- |
| 输出 `O(1)` 的小例（fixture、`a~U(0,1)`） | `ATOL` | fp32 `1e-5`、bf16 `2e-2` |
| 跨量级或存在抵消 | `(K*eps32 + eps_out) · Σ\|项\|` | 实现见 `tests/test_combine_kernel.py::_cond_bound`，`margin=4` |
| 不推荐 | 逐元素 `rtol`（分母取 `\|Σ\|` 或 `\|ref\|`） | 抵消元素上必然假红 |

### 15.4 scatter 的实测结论

同一输入下 `combine_scatter` 与 `combine_gather` 差 0.0，且连续 20 次运行位级相同。

结论按“未观测到差异”记录，不按“确定”记录：

- PyTorch 文档明确写了 CUDA 上重复索引的 `index_add_/scatter_add_` 不确定；
- 本次形状 `T=32, K=4`、加数量级相近，顺序变化可能落在同一舍入格点上；
- 因此这条路径**不能**作为契约依据，也不能因为“跑 20 次一样”就进生产路径；
- 若要让差异显现，需让 `a` 跨量级（如 `10 ** randn`）或加大 K，并记录观测结果。

### 15.5 “batch 同伴改变”的构造定义

为避免各说各话，统一为：

```text
在目标 batch 的 eid/X 前面拼接若干无关 token
→ 重新计算 layout
→ 跑 combine
→ 只取目标 token 对应的行, 与单跑结果比位级
```

“token 行重排”则用另一条：打乱行序、重算 layout、按 token id 还原后比位级。

### 15.6 kernel 验收的固定判据

任何 kernel 版本只需回答两个问题：

1. 与 `combine_gather` 是否位级相等；若不等，先确认是否被编译成 FMA（少一次舍入属预期差异，
   此时判据降级为“与 gather 的差异不超过每步 1 ulp，且重复运行位级稳定”，并把结论写进本节）；
2. 与 `combine_oracle` 的误差是否在 15.3 的阈值内。

两问的答案必须分开报告：位级相等不蕴含数值正确，数值接近也不蕴含可重复。

**已测结论（2026-11-24，`ops/triton/combine.py` 首版）**

| 检查 | fp32 | bf16 |
| --- | --- | --- |
| kernel 与 gather 位级相等 | 否 | **是**† |
| 最大差 | 4.8e-07 | 0 |
| kernel 与 oracle 最大差 | 2.6e-07 | 1.3e-02 |
| BLOCK_T 16→64 位级不变 | 是 | 是 |

† 仅在该组实测配置下成立，见下面的解读与警告。

解读：

- fp32 的 4.8e-07 来自 `acc += z_k * a_k` 被合成 FMA（一次舍入），参考实现是
  “先乘后加”（两次舍入）。这是**预期差异**，判据按每步 1 ulp 处理；
- 在 `T=64, K=4, H=128` 这组实测配置下，bf16 输出时 fp32 层的 FMA 差异被最终舍入抹平，
  因此与 gather 位级相等；所以“位级相等”的结论**必须带上输出 dtype 与配置**；
- **该结论不能推广**：K 更大、或权重跨量级时，fp32 层的差异可能跨过 bf16 的舍入边界而
  保留下来，表现为“差 1 个 bf16 ulp”。因此报告里写“位级相等”时必须同时给出配置；
  对未测配置的正确判据是“与 gather 的差不超过 1 个 ulp 上界”，而不是要求位级相等；
- `BLOCK_T` 改变不改变位模式，说明每个 token 的 K 项确实关在同一 program 内，这是
  确定性路径的结构性证据，比任何单次位级比较更强。

### 15.7 上游基线实测（vLLM `moe_sum`，2026-11-25）

**为什么要测**：计划要求“先测基线，若已有确定性则如实报告”。不能预设上游不确定。

**方法**

```python
import vllm._custom_ops as ops
ops.moe_sum(x[T,K,H], out[T,H])     # 输入是已加权的槽输出, 只沿 topk 维求和
```

隔离调用，不经过 vLLM 的 MoE 模块，避免 Router/GEMM 干扰。

**配置矩阵**（每组重复 20 次，比较位级）

| 形状 T,K,H | `a` 均匀 | `a` 跨量级 `10**randn` |
| --- | --- | --- |
| 16, 2, 32 | 0 次不同 | 0 次不同 |
| 256, 4, 128 | 0 次不同 | 0 次不同 |
| 1024, 8, 256 | 0 次不同 | 0 次不同 |

数值上都等于 `x.to(float64).sum(1)`，误差在 `1e-4` 量级内。

**结论（按“未观测到差异”记，不按“确定”记）**

- 上述 6 组配置、20 次重复内，`moe_sum` 的位级结果没有变化；
- 这不等于它保证确定：调用次数与配置是采样，PyTorch/vLLM 文档对原子类归约仍标注不确定；
- 因此本项目**不声称修复了上游的不确定性**。

**口径调整（影响报告与简历写法）**

| 错误表述 | 正确表述 |
| --- | --- |
| 我们的实现修复了合并算子的不确定性 | 我们提供了一条**归约顺序可解释、成本可测**的确定性路径，并给出与上游基线的实测对照 |
| 上游不确定，我们是确定的 | 上游在已测配置下未观测到差异；我们的实现把顺序写死在代码结构里（静态 j 循环 + 单 program 归约），不依赖调度 |

这一条必须在 W4 报告里显式写，否则一旦别人复现出“上游也稳定”，叙述就站不住。

### 15.8 契约 ↔ 实现映射

改动 kernel 前先查这张表，判断“动的是哪条契约”。

| 契约条款 | 实现位置 | 由什么保证 | 由哪条测试守 |
| --- | --- | --- | --- |
| `j` 升序累加 | `kernel_combine_tokens` 的 `tl.static_range(K)` | 顺序固定，无树形归约 | `test_block_invariance` |
| 每 token 的 K 项不跨 program | grid 只在 T/H 维切分 | 归约在寄存器内完成 | `test_block_invariance` |
| 累加 dtype = float32 | `acc = tl.zeros(..., tl.float32)` | 显式声明 | `test_vs_oracle` |
| 输出 dtype = 输入 dtype | `acc.to(Y_ptr.dtype.element_ty)` | 显式 cast | `test_vs_gather`（bf16 位级） |
| 不用原子 | kernel 内无 `atomic` | 设计约束 | `test_no_atomic_no_sum` |
| 段内顺序无关 | `pos` 只作读地址 | 由 W3 契约保证 | `test_pos_composition` |
| `pos` 与 `perm` 互逆 | `kernel_build_perm` 写 `pos[s]=row` | 逐槽写入 | `test_pipeline.py::check` |
| 缓冲区 capacity 形状 | `max_blocks(...) * B` | 分配时固定 | `test_combine_cost::test_metadata_bytes` |

### 15.9 实现变体的编译期画像与测量纪律（2026-11-25）

#### 15.9.1 画像：只依赖编译产物，与负载无关

下表来自 `n_regs / n_spills / metadata.shared / cuobjdump -sass`，**不受共享机争用影响**，可复现。取 `bt=16, num_warps=8`：

> 2026-11-25 在 RTX 4090 / triton 3.7.1 上重跑核对：`v1(16,128,8)` = 48 regs / 24 LDG / 8×128bit，`v2(16,128,8)` = 58 regs / smem 128 / 10 LDG，`v2(32,64,8)` = 40 regs / smem 0，**与本表一致**（原始 CSV：`docs/evidence/w4_4090/regs_4090.csv`）。说明这套画像只由 triton 版本决定，跨卡稳定。

| 变体 | bh | regs | spills | smem | CTA/SM | warps/SM | LDG | 128 位 | 标量 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | 64 | 38 | 0 | 0 | 6 | 48 | 24 | 0 | 24 |
| v1 | 128 | 48 | 0 | 0 | 5 | 40 | 24 | 8 | 16 |
| v1 | 256 | 70 | 0 | 0 | 3 | 24 | 48 | 16 | 32 |
| v2 | 64 | 40 | 0 | 128 | 6 | 48 | 10 | 0 | 10 |
| v2 | 128 | 58 | 0 | 128 | 4 | 32 | 10 | 8 | 2 |
| v2 | 256 | 98 | 0 | 128 | 2 | 16 | 18 | 16 | 2 |

三条可复用的规律：

1. **每线程元素数决定访存宽度**：`elements/thread = BLOCK_H / (num_warps*32 / BLOCK_T)`。`bh=64, w=8, bt=16` 时只有 4 个元素（8 字节），凑不出 16 字节的 `LDG.E.128`，退化成标量 —— 与 v1/v2 无关。所以 `bh=64` 在指令数上是劣势方向。
2. **`spills` 只在大 tile 配少 warp 的角落出现**：v1 仅 `bt32/bh512/w4`（136）；v2 仅 `bt16/bh512/w4`（52）、`bt32/bh256/w4`（56）、`bt32/bh512/w4`（216）。72 个配置中 68 个为 0。
3. **`v2` 的 `tl.gather` 有降级路径**：`bt32/bh64/w8` 下 `smem=0`（走 warp shuffle），同时保持 48 warps/SM、40 regs。这是 v2 唯一"无共享内存往返"的组合。

#### 15.9.2 两条被否掉的假设

| 假设 | 检验方式 | 结果 |
| --- | --- | --- |
| v1 的行读没有向量化 | SASS 数 `LDG.E.128` | **否**。`bt16/bh128/w8` 下 v1 与 v2 都是 8 条 128 位 load，访存模式一致 |
| K 次 load 被 `pos` 的地址依赖串行 | SASS 里 load 段的连续长度 | **否**。两版的连续 load 段 ≈ LDG 总数（v1 22~24/24，v2 10/10），全部排在 `FFMA` 之前 |

**教训**：PTX 的 load 计数不可用。实测同一 kernel 在 PTX 里有 136 条 `ld.global`，其中 8 条读同一个地址（广播物化），`ptxas` 做 CSE 后 SASS 只剩 24 条。任何"按 PTX 数指令"的结论都不成立，必须用 `cuobjdump -sass`。

截至本节，**v1 与 v2 的性能差异在静态层面无法归因**：v2 的总指令更多（440 vs 304）、barrier 更多（47 个）、占用率更低（32 vs 40 warps），但曾观测到更快。这条差异必须靠运行时计数器裁决，不能靠读汇编。

#### 15.9.3 测量纪律

共享机（A40×4，多租户）上的计时不可入档。规则：

1. **准入条件**：`nvidia-smi` 的 `utilization.gpu < 10%`、`utilization.memory < 5%`、`clocks.sm` 无降频。`scripts/bench_combine.py` 在 `BENCH=1` 时先打印这张表。
2. **同轮标尺**：每次测量都在同一轮插入一个同尺寸的顺序 device copy，结论报"占标尺的百分比"，不报绝对 GB/s。争用会同时压低两者，比值近似不变。
3. **有效性判据**：`IQR / median ≤ 5%`；ABBA 交错至少 5 轮。
4. **争用窗口的数字不入档**，只保留在 `snapshot.sh` 的原始日志里，不写进本文档、不写进周报。

依据：同一份代码在争用窗口内实测 ~172 GB/s，在安静窗口内实测 ~537 GB/s，差 3 倍全部来自外部租户（`util 100%`、`memory.used 41.8 GiB`、`SM 1575 MHz` 降频）。因此**绝对 µs 与"倍数"都不可跨窗口比较**。

#### 15.9.4 数据状态（已由 15.10 补齐）

- prefill（`T=8192, K=8, H=2048, bf16`）的可信带宽与 v1/v2 比值：**已取得**，见 **15.10.2**（921.6 GB/s，v2/v1 = 1.001×）。
- 曾观测到 v2 约 2× 于 v1（A40、`bh=128`，单次）：在 4090 独占窗口未复现（打平）。**两个都只在各自卡型上成立**，跨卡不外推（理由见 15.10.5 第 2 条）。
- decode（`T=8`）的耗时：**已取得**，见 **15.10.3**（v1 77.1 µs、v2 82.5 µs、api 比 kernel-only 多 20%）。

已确定、可写入结论的部分：

- v2 与 v1 **位级相等**，覆盖 `K ∈ {2,3,8}` × `{fp32,bf16}` × `(1,3)/(37,2047)/(256,128)`，含 `smem=0` 的降级路径；
- `num_warps` 不改变两版的位模式；
- 确定性来源与 v1 相同：`tl.static_range(K)` 升序 + 单 program 内归约 + float32 累加 + 无原子。

#### 15.9.5 测量入口与口径（2026-11-25 修订）

四条入口，职责分开：

| 脚本 | 用途 | 关键约束 |
| --- | --- | --- |
| `scripts/inspect_kernel.py` | 编译期画像 | 不测时间；`a` 必须 fp32，与计时同 dtype |
| `scripts/bench_combine.py` | A/B 计时 | `QUICK=1` 干跑 / `BENCH=1` 计时；位级不过直接 `exit 1` |
| `scripts/profile_combine.py` | ncu 单点 | 一进程一配置，打印 `launch_skip` 供 `--launch-skip` 对上 |
| `scripts/probe_ncu.sh` | 开卡自检 | 末尾输出 `VERDICT: NCU_OK` / `NCU_UNAVAILABLE` |

**dtype 纪律**：三条入口统一 `Zp=bf16`、`a=fp32`、`pos=int32`。`a` 的 dtype 是 `a_ptr` 的 element_ty，属于 specialization 参数，改了就是另一个二进制。曾出现 `bench` 用 bf16 `a`、画像用 fp32 `a`，两边讨论的不是同一个 kernel。15.9.1 的表是 **fp32 `a`** 口径，已用 `inspect_kernel.py` 重出核对：`v1(16,128,8)` = 48 regs / 24 LDG / 8 条 128 位；`v2(16,128,8)` = 58 regs / smem 128 / 10 LDG。

**fp32 权重下 kernel 与 gather 不再位级相等**：实测 `T=8192` 时 `max|kernel-gather| = 3.1e-2`，而 |值|≈3 处 bf16 的 1 ulp 正是 0.031，所以这是 FMA 少一次舍入造成的 ulp 级差，不是 bug。结论：**"v1 与 gather 位级相等"只在 bf16 权重口径下成立，不能当通用判据**；通用判据只有 **v2 与 v1 位级相等**（同 dtype、同配置、同 `num_warps`）。

**分位数**：`IQR = Q3 − Q1`，线性插值。此前脚本用 `max − min` 却标 `IQR`，已改。

**标尺定位**：同窗口的顺序 copy，只做异常检测与口径对照，**不作天花板、不用于证明达标**。理由：copy 与 gather 的读写比不同、缓存行为不同、争用敏感度也不同。正式结论必须报：绝对延迟、离散度、配对加速比、逻辑带宽（注明字节口径）、环境（卡型/时钟/独占证据）。

**ncu 与 bench 不可混用**：ncu 默认锁频，且 replay 之间清缓存；`do_bench` 是 warmup 10 + rep 100 连跑、**不 flush L2**。所以 ncu 的数字只用于归因（比例、命中率、停顿分解），不引用其绝对时长。

**实验室机器探测结果（2026-11-25）**：`RmProfilingAdminOnly:1`、非 root、未装 `ncu` → `VERDICT: NCU_UNAVAILABLE`。因此 profile 只能在给 root 的机器上做，租卡时要先确认能否 `sudo`。

### 15.10 W4 实测：RTX 4090 独占窗口（2026-11-25）

#### 15.10.1 环境与测量信封

| 项 | 值 |
| --- | --- |
| 机器 | 租用 4090 单卡（`sa7uyi6w.vm`），24 GB，独占 |
| 卡 | RTX 4090，128 SM，**L2 = 72 MB**，`clocks.max.sm = 3105 MHz` |
| 驱动 | 580.173.02 |
| 软件 | torch 2.6.0+cu124，**triton 3.7.1**（与实验机同版本），python 3.12.3 |
| 环境重建 | `bash scripts/setup_env.sh 3.7.1`（含 apt 锁、轮子架构/大小校验的踩坑处理） |
| 独占证据 | 跑前 `utilization.gpu = 0%`、`memory.used = 1 MiB`、`SM 210 MHz`（空闲态） |
| 信封 | `logs/snap_ab_1125_2231/`（commit / status / env / gpu_before|after / cmd / stdout / run） |
| 原始证据 | `docs/evidence/w4_4090/`（A/B 输出、逐轮样本、两次 ncu、画像 CSV） |
| 形状 | prefill `T=8192, K=8, H=2048`，`Zp=bf16`，`a=fp32`，`pos=int32` |

字节口径：`moved = (T·K·H + T·H)·2 = 301,989,888 B (288 MiB)`，带宽 = `moved / median`。

#### 15.10.2 A/B 结果（prefill，7 轮 ABBA）

| 配置 | median µs | Q1–Q3 | IQR/med | GB/s | 占标尺 | api µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 标尺（顺序 copy 544 MiB） | 619.1 | — | — | **920.5** | 100% | — |
| v1 (16,128,8) | **327.7** | 327.7–327.9 | 0.1% | **921.6** | 100.1% | 327.9 |
| v2 (16,128,8) | **327.9** | 327.9–327.9 | 0.0% | **921.1** | 100.1% | 328.0 |
| v2 (32,64,8) 探索点 | 345.0 | 345.0–345.4 | 0.1% | 875.4 | 95.1% | — |

**配对加速比 v2/v1 = 1.001× [0.999, 1.001]（n=7 逐轮比）→ 打平。**

- kernel-only 与 api 只差 0.2 µs：prefill 下分配开销可忽略（decode 下不是，见 15.10.3）。
- 有效带宽 **921.6 GB/s = 标称 1008 GB/s 的 91.4%**，且与顺序 copy 的 920.5 GB/s 持平。

#### 15.10.3 decode（T=8，记录不验收）

| 配置 | median µs | IQR/med | api µs | 配对比 |
| --- | ---: | ---: | ---: | ---: |
| v1 (16,128,8) | 77.1 | 2.0% | 92.2 | — |
| v2 (16,128,8) | 82.5 | 1.2% | 98.1 | 1.070× |
| v2 (32,64,8) | 83.0 | 1.4% | — | — |

- 该形状只搬 288 KiB，**完全落在 72 MB L2 内**（标尺因此虚高到 2038 GB/s，不可用）；
- 77 µs 是**启动/延迟主导**，与带宽无关；
- **api 比 kernel-only 多 15.1 µs（20%）**：小形状下分配开销才是主项；
- v2 在 decode 上慢 7%，超过 5% 门限 → **decode 选 v1**，并把"融合/图捕获"留给 W5。

#### 15.10.4 ncu 归因（`--clock-control base --cache-control all`，各采 1 次 launch）

| 指标 | v1 | v2 |
| --- | ---: | ---: |
| `dram__throughput.avg.pct_of_peak` | **94.17%** | **94.08%** |
| `dram__bytes_read.sum` | 269.00 MB | 268.98 MB |
| `dram__bytes_write.sum` | 26.66 MB | 26.89 MB |
| `lts__t_sector_hit_rate.pct` | 13.34% | 13.32% |
| `l1tex__t_requests…global_op_ld.sum` | 1,572,864 | **655,360** |
| `l1tex__t_sectors…global_op_ld.sum` | 10,485,760 | 8,912,896 |
| `l1tex__t_bytes…global_op_ld.sum` | 335.54 MB | 285.21 MB |
| **`sector_eff = bytes/(sectors×32)`** | **1.000** | **1.000** |
| `smsp__average_warps_issue_stalled_long_scoreboard…ratio` | 141.03 | 51.65 |
| `…stalled_barrier…ratio` | 0 | 24.83 |
| `…stalled_mio_throttle…ratio` | 1.70 | 8.30 |
| `smsp__warps_eligible.avg.per_cycle_active` | 0.06 | 0.14 |
| `smsp__warps_active.avg.pct_of_peak` | 70.80% | 61.23% |
| `launch__registers_per_thread` | 48 | 58 |
| `launch__waves_per_multiprocessor` | 12.8 | 16 |

**判读（按任务书 §4.3 的表）**

1. 两版 `dram__throughput` 都 ≥ 94%，且 `warps_eligible` 只有 0.06 / 0.14（远低于 0.5）→ **命中"带宽墙"判据，停止优化即达标**。
2. `sector_eff = 1.000`（两版）：**合并访问已经完美**，没有可回收的浪费。用"每请求扇区数"判断会误判——v1 是 6.67、v2 是 13.6，但两者都完全合并，因为每请求字节数不同（213 B vs 435 B）。
3. v1 的代价**真实存在但被墙掩盖**：请求数 2.4×、L1 字节 1.18×（335.54 / 285.21），而 **DRAM 字节几乎相同**（269.00 / 268.98）——所以省下的只是发射开销，在 94% 带宽墙上一分不省。
4. v2 的 `barrier` 停顿 24.83 来自 `tl.gather` 的共享内存往返（每线程 47 个 `bar.sync`），在墙面前同样不体现。

#### 15.10.5 结论与后续

| 项 | 结论 |
| --- | --- |
| P2 性能 | **达标（撞带宽墙）**：921.6 GB/s = 91.4% 标称、94% ncu sustained、100.1% 顺序 copy |
| v1 vs v2 | **打平**（1.001×，IQR 0.1%），按任务书 §6 走**分支 C** |
| 是否写 v3 | **不写**。合并已完美、带宽已到墙，v3 无处着力 |
| decode | 选 v1；v2 慢 7%；分配开销占 20%，留给 W5 的融合/图捕获 |
| W4 主线 | 收敛为"确定性实现 + 零 D2H + 成本可测"，性能段引用本节数字 |

**口径限制（引用本节数字时必须一起说）**

1. **ncu 的绝对时长不可与 bench 比**：ncu 锁 base clock 且 replay 间清缓存，本节只取它的比例与停顿分解。
2. **不可跨卡外推**：4090（128 SM / L2 72 MB / 920 GB/s 实测）与 A40（84 SM / L2 6 MB / 696 GB/s）差别太大。A40 上曾观测到 v2 快约 2×（单次、未复现），在 4090 上打平——两者都是真实现象，但**"快 2×"与"打平"都不能离开卡型单独引用**。
3. **`do_bench` 不 flush L2**：prefill 的 `Zp` 是 268 MB，远超 L2，影响可忽略；decode 完全驻留 L2，因此 decode 数字只说明启动开销。
4. **`bh=64` 不再考虑**：§15.9.1 已给出原因（每线程元素数不足 → 退化成标量 `LDG.E`），本节实测 `v2(32,64,8)` 是 95.1% 标尺，确实更慢。

> backward 的契约、形态与编制期事实见 **docs/backward.md**（W5）。
