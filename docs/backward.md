# W5 反向：`combine` / `permute` 的 backward、Autograd 封装与整层验证

> 对应 `[[W5 理论与源码资源（反向与自动微分）]]` 与计划 W5（11-29～12-05）。
> 前向见 `docs/determinism.md` §15（`Y[t,h] = Σ_j a[t,j]·Zp[pos[t,j],h]`，`j` 升序、单 program、fp32 累加、无原子）。
> 本篇记录 **`combine` 与 `permute` 两条 backward 的契约、形态、Autograd 保存张量审计、编制期事实与整层验证结果**；正式计时未取得（见 §8）。

---

## 1. 数学与整层梯度链

```text
前向:  X[T,H]  ──(permute)──►  Xp[tk_pad,H]  ──(Experts)──►  Zp[tk_pad,H]  ──(combine)──►  Y[T,H]
反向:  dX[T,H] ◄──(permute bwd)── dXp[tk_pad,H] ◄──(Experts bwd)── dZp[tk_pad,H] ◄──(combine bwd)── dY[T,H]
```

两条自研算子的反向公式：

```text
# combine backward
dZp[pos[t,j], h] = a[t,j] · dY[t,h]                 逐元素，h 方向不累加
da[t,j]          = Σ_h dY[t,h] · Zp[pos[t,j], h]    沿 H 维归约

# permute backward (专家支路贡献 dX_expert)
dX_expert[t, h]  = Σ_{j=0}^{K-1} dXp[pos[t,j], h]   沿 K 维归约，j 升序
```

三条结构性事实（直接决定 kernel 形态）：

1. **`pos` 是 slot→row 的双射**（W3 契约：每个有效 token-expert 对恰好占一行），所以 `dZp` 的每一行只被一个 `(t,j)` 写一次 → **`combine_backward` 不需要原子**；
2. **`da` 必须沿 `H` 归约**，因此 `combine_backward` 被迫用 1D `grid=(T,)`（把整条 `H` 维锁在单个 program 内串行分块，避免跨 program 原子加或二趟归约）；
3. **`dX_expert` 只沿 `K` 归约，`T` 与 `H` 均互相独立**，因此 `permute_backward` 采用 `pos` 视角 gather-sum（避免 `perm` 视角 scatter 引发的原子写），并采用 2D `grid=(cdiv(T, BT), cdiv(H, BH))`，与 `combine` forward 同构。

注意 `da` 里**没有 `a`**：`a` 的梯度是与槽输出的内积。Router 参与梯度时，`dX = dX_expert + dX_router` 由 PyTorch Autograd 自动合流。

---

## 2. `combine_backward` 契约

| # | 条款 | 由什么保证 | 由哪条测试守 |
| --- | --- | --- | --- |
| C1 | `dZp` 不使用原子（双射保证无写冲突） | 源码无 `atomic` | `test_kernel_no_atomic` |
| C2 | `full_cover=False` 时未被 `pos` 引用的行保持 0；`full_cover=True` 时走 `empty` 省 memset | wrapper 按 `full_cover` 选 `zeros`/`empty` | `test_kernel_untouched_rows_stay_zero`、`test_full_cover_uses_empty_not_zeros` |
| C3 | `da` 的归约 = 单 program + h 升序分块 + 块内树形；**`BLOCK_H` 改变会改变位模式** | `tl.range` 升序 + `tl.sum(axis=1)` | 文档条款 + `test_kernel_repeat_bitwise`（同配置位级） |
| C4 | `dZp`/`da` 内部一律 fp32，只在 store 前 cast 一次 | `acc` 与 `val` 均 fp32 | 代码审阅 + `test_kernel_matches_autograd` |
| C5 | 同配置重复运行，`dZp` 与 `da` 都位级相等 | 无原子 + 固定归约顺序 | `test_kernel_repeat_bitwise`（5 次） |
| C6 | `need_da=False` 时 `da` 返回 `None`，且**不读 `Zp`**；`dZp` 与 `need_da=True` 位级相等 | `NEED_DA: tl.constexpr` 双特化 | `test_kernel_needs_da_false_keeps_dzp` + 画像（§5 `LDG.E.128 = 0`） |
| C7 | `need_dzp=False` 时 `dZp` 返回 `None`，且**不分配 `[tk_pad, H]` 缓冲、不写 `dZp`**；`da` 与全量位级相等 | `NEED_DZP: tl.constexpr` 双特化 + 条件分配 | `test_kernel_need_dzp_false_returns_none`、`test_kernel_switches_bitwise_consistent` |

**C3 是 `combine_backward` 与 `combine` forward / `permute_backward` 最重要的一处不同**：后两者只沿 `K` 归约、不跨 `H` 归约，具备强 `BLOCK` 不变性；`da` 必须跨 `H` 归约，`BLOCK_H` 一变归约树就变，因此 `da` 的判据是“同配置 run-to-run 位级稳定 + 条件化界内”，**不要求 `BLOCK_H` 不变性**。

### `tk_pad` 校验条款

`combine_backward(..., tk_pad: int | None = None)`：

- `need_da=True` 时：`Zp` 必须为 2D 连续浮点张量；`tk_pad` 默认取 `Zp.shape[0]`，显式传入时需满足 `0 <= tk_pad <= Zp.shape[0]`；
- `need_da=False` 时：若传 1D `empty(0)` 占位 `Zp`（如 `CombineFunction` 省显存路径），**必须显式传入 `tk_pad`**，漏传直接抛 `ValueError`（杜绝静默退化为 `tk_pad=0`）；
- `need_da=False` 且 `need_dzp=False` 视为调用方错误，显式抛 `ValueError`；
- **W6 衔接备注**：当前 `tk_pad` 为 Python `int`；W6 若直连 `organize_tokens` 的零 D2H 路径（`Xp[capacity, H]` + device 标量 `layout.tk_pad`），需把“分配行数”与“device 有效行上界”拆开，避免回读同步或用 capacity 冒充真实行数。

### 与 reference 的口径差异

`reference/combine_backward_ref.py` 把 `dY`/`dZp` 统一转 **fp32**（便于对照），kernel 则按契约返回 `Zp.dtype`。测试里 dtype 断言只对 kernel 生效（`dZp.dtype == Zp.dtype`），reference 只比数值。

---

## 3. `combine_backward` 形态

```text
grid = (T,)                                  # 一个 token 一个 program
tile = [BLOCK_K, BLOCK_H],  BLOCK_K = next_pow2(K)
H 方向: for h in tl.range(0, H, BLOCK_H)      # 升序, 运行期边界
  dY_h = load dY[t, h:h+BH]                   → [BH]
  if NEED_DZP:
    dZp[pos_k, h:h+BH] = a_k[:,None]*dY_h[None,:]  → store [BK, BH]（双射直写，无原子）
  if NEED_DA:
    acc += tl.sum(dY_h[None,:]*z, axis=1)     → [BK]
if NEED_DA:
  da[t, :] = acc
```

`tl.sum` 的 `axis=1` 是 H（允许）；`axis=0` 是 K（**禁止**，那是对 K 维归约）。

---

## 4. 流量账

| 算子 / 模式 | 读 | 写 | 合计（`T=8192, K=8, H=2048, bf16`） |
| --- | ---: | ---: | ---: |
| `combine_backward` (`need_da=True, need_dzp=True`) | `T·K·H`（Zp）+ `T·H`（dY） | `T·K·H` | `2·TKH + TH` ≈ **570 MB** |
| `combine_backward` (`need_da=False, need_dzp=True`) | 仅 `T·H` | `T·K·H` | `TKH + TH` ≈ **285 MB** |
| `combine_backward` (`need_da=True, need_dzp=False`) | `T·K·H` + `T·H` | 仅 `T·K` | `TKH + TH` ≈ **285 MB** |
| `permute_backward` | `T·K·H`（dXp） | `T·H`（dX） | `TKH + TH` ≈ **285 MB** |

下界 = 字节 / 该机顺序 copy 标尺：4090（920 GB/s）≈ **0.62 / 0.31 ms**；A40（696 GB/s）≈ **0.82 / 0.41 ms**。

---

## 5. `combine_backward` 编制期事实（可复现，与负载无关）

`T=8192, K=8, H=2048`，`Zp=bf16`、`a=fp32`、`pos=int32`；18 组配置 **全部 `spills = 0`**。

| need_da | BLOCK_H | warps | regs | smem | `LDG.E.128` | 标量 LDG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| True | 128 | 4 | 40 | 256 B | 1 | 4 |
| True | 256 | 4 | **48** | 512 B | 2 | 6 |
| True | 256 | 8 | 40 | 512 B | 1 | 4 |
| True | 512 | 4 | 56 | 1024 B | 4 | 10 |
| False | 128 | 8 | 28 | **0** | **0** | 10 |
| False | 256 | 4 | **36** | 512 B | **0** | 6 |
| False | 512 | 4 | 40 | 1024 B | **0** | 10 |

三条可入档的结论：

1. **`spills = 0`**，最重的配置（`BH=512, w=2`）也只有 106 regs；
2. **`need_da=False` 时 `LDG.E.128 = 0`** —— 编译器把整条 `Zp` 读消掉了（不是“算了再丢”）。这是 C6 “省读”的结构证据，比位级测试强；
3. **`smem ≠ 0` 的来源是 `tl.sum(..., axis=1)`**：跨线程归约需要 scratch。`need_da=False` 在 `BH=128/w=8` 时 `smem = 0`（没有归约就没有 scratch），反向印证了这一点。

---

## 6. `permute_backward` 与 Autograd 封装

### `permute_backward` 形态与契约

```text
grid = (cdiv(T, BLOCK_T), cdiv(H, BLOCK_H))   # T 与 H 均独立，切到 2D grid
acc = zeros([BLOCK_T, BLOCK_H], fp32)
for j in tl.static_range(0, K):               # j 升序，编译期展开
  pos_tj = load pos[t_idx, j]                 → [BLOCK_T]
  mask_pos = mask_t & (pos_tj >= 0) & (pos_tj < tk_pad)
  acc += load dXp[pos_tj, h_idx] (fp32)
store dX[t_idx, h_idx] = acc.to(dX.dtype)
```

- **无原子 + 强确定性**：每个 `(t, h)` 只由单个 program 写一次；归约严格按 `j` 升序在 fp32 内完成，**切换 `BLOCK_T / BLOCK_H / num_warps` 仍位级不变**（与 `combine` forward 同等级）；
- **padding 隔离**：`pos` 仅指向有效物理行，即使 `dXp` 的所有 padding 行填 `NaN` 也不会被读取或污染 `dX`。

### Autograd 封装与保存张量审计

两个自定义算子均采用 `forward` + `setup_context` + `@once_differentiable` `backward`（显式拒绝二阶导）：

| 算子 | 入口 | `saved_tensors` 策略 | 审计测试 |
| --- | --- | --- | --- |
| `CombineFunction` | `combine(Zp, pos, a)` | 仅当 `ctx.needs_input_grad[2]`（求 `da`）时保存 `(Zp, pos, a)`；否则只存 `(pos, a)`，不持有 `[tk_pad, H]` 的 `Zp` | `test_saved_tensors_audit`、`test_needs_input_grad_mapping`、`test_no_double_backward` |
| `PermuteFunction` | `permute(x, perm, pos, K)` | **只保存 `pos`**（`[T, K]` int32），绝不持有 `X` 或 `Xp` | `test_saved_tensors_audit`、`test_no_double_backward` |

---

## 7. 数值、重复性与整层分离验证（已取得）

W5 全部 5 个测试文件联合回归（A40）：**82 passed in 17.19s**。

| 测试文件 | 用例数 | 覆盖要点 |
| --- | ---: | --- |
| `tests/test_combine_backward.py` | 31 | autograd/闭式/fp64 oracle 互证、fp64 `gradcheck`、手算核对、条件化界、5 次位级重复、无原子、`need_da`/`need_dzp` 开关与 `empty(0)`+`tk_pad` 契约、padding 保持 0、`T=0` |
| `tests/test_combine_autograd.py` | 19 | forward 位级相等、`Zp+a / onlyZp / onlyA / none` 四组合梯度对账、`needs_input_grad` 映射、`saved_tensors` 审计、禁二阶导、`full_cover` `empty/zeros` 验证、非连续 `dY` + padding 行 |
| `tests/test_permute_backward.py` | 12 | 手算核对、独立 `perm` autograd + fp64 oracle 双参考（含 `K=5, T=37, H=2047`）、padding 填 `NaN` 不泄漏、5 次重复 + `BLOCK_T/BLOCK_H/num_warps` 位级不变、无原子、`T=0`、预分配 `dX` |
| `tests/test_permute_autograd.py` | 14 | forward 位级相等、`gradX / noGrad` 梯度对账、仅存 `pos` 审计、禁二阶导、非连续 `dXp` + padding `NaN`、接入下游 `silu(Xp + bias)`（含非零 padding 梯度）链式反传 |
| `tests/test_moe_backward.py` | 6 | **固定路由**（fp32/bf16，含空专家与块对齐 padding）与 **Router 参与梯度**（避开 top-k 切换点、`norm_topk_prob=False/True`）分离对照 float64 `MoEReference`；验证 `dX = dX_expert + dX_router`、`Σγ = 0`、重归一化对未选中 logit 梯度的差异、Top-1 重归一化 Router 梯度为 0 |

容差口径统一承袭 W4（禁用逐元素 `rtol`）：
- `combine_backward`：`da` 用 `(H·eps32 + eps_out)·Σ|dY·z|·4`，`dZp` 用 `(2·eps32 + eps_out)·|a·dY|·4`；
- `permute_backward`：`dX` 用 `(K·eps32 + eps_out)·Σ|dXp|·4`；
- 整层多算子链（`test_moe_backward.py`）：按参考梯度峰值的缩放绝对误差界（`fp32: 1e-5`，`bf16: 3e-2`）。

---

## 8. 未取得与 W6 衔接项

- **计时**：实验室四张 A40 长期 53–100% 占用、33–41 GB 显存，未在争用窗口测延迟。§4 下界留档，待独占/空闲窗口补测；
- **ncu**：`combine_backward` 两种 `need_da` 模式下 `dram__bytes_read.sum` 应差 ≈ 268 MB；`permute_backward` 在 `(4, 256, 4)` 与 `(16, 128, 8)` 两种 tile 下的带宽利用率，均待空闲窗口一并补入 `docs/experiments.md`；
- **W6 训练循环前两处隐式同步清理**：
  1. `CombineFunction.forward` 调 `combine_tokens_v2` 时传 `check_pos=False`（消除每层每步的 D2H 值域检查同步）；
  2. `PermuteFunction` 接入 `organize_tokens` 时直接复用 device 标量 `layout.tk_pad`（消除 `permute_rows` 独立路径的小 H2D）。

---

## 9. 相关

- `combine` 反向：`ops/triton/combine_backward.py`、`ops/triton/combine_autograd.py`、`reference/combine_backward_ref.py`
- `permute` 反向：`ops/triton/permute_backward.py`、`ops/triton/permute_autograd.py`、`reference/permute_backward.py`
- 判据：`tests/test_combine_backward.py`、`tests/test_combine_autograd.py`、`tests/test_permute_backward.py`、`tests/test_permute_autograd.py`、`tests/test_moe_backward.py`
- 前向契约：`docs/determinism.md` §15；实验台账：`docs/experiments.md`

