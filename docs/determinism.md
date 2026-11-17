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
