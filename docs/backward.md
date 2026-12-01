# W5 反向：combine 的 backward 契约与实测

> 对应 `[[W5 理论与源码资源（反向与自动微分）]]` 的手写阶段。
> 前向见 `docs/determinism.md` §15（`Y[t,h] = Σ_j a[t,j]·Zp[pos[t,j],h]`，`j` 升序、单 program、fp32 累加、无原子）。
> 本篇是 **backward 的契约、形态与编制期事实**；计时未取得（见 §6）。

---

## 1. 数学

```
dZp[pos[t,j], h] = a[t,j] · dY[t,h]                 逐元素，h 方向不累加
da[t,j]          = Σ_h dY[t,h] · Zp[pos[t,j], h]    对 H 归约
```

两条结构性事实（决定了 kernel 形态，不是风格选择）：

1. **`pos` 是 slot→row 的双射**（W3 契约：每个 token-expert 对恰好占一行），所以 `dZp` 的每一行只被一个 `(t,j)` 写一次 → **不需要原子**；
2. **`da` 要对 H 归约**，因此必须在一个 program 内算完；若把 H 也切到 grid 上，`da` 就需要跨 program 相加（原子或二趟归约），直接违反 C1/C3。代价是 H 方向串行分块。

注意 `da` 里**没有 `a`**：`a` 的梯度是与槽输出的内积。写成 `a·dY` 是最常见的错。

## 2. 契约

| # | 条款 | 由什么保证 | 由哪条测试守 |
| --- | --- | --- | --- |
| C1 | `dZp` 不使用原子（双射保证无写冲突） | 源码无 `atomic` | `test_kernel_no_atomic` |
| C2 | 未被 `pos` 引用的行**保持调用方给的值**（默认 0） | wrapper 用 `zeros_like` | `test_dzp_untouched_rows_stay_zero` |
| C3 | `da` 的归约 = 单 program + h 升序分块 + 块内树形；**`BLOCK_H` 改变会改变位模式** | `tl.range` 升序 + `tl.sum(axis=1)` | 文档条款 + `test_kernel_repeat_bitwise`（同配置位级） |
| C4 | `dZp`/`da` 内部一律 fp32，只在 store 前 cast 一次 | `acc` 与 `val` 均 fp32 | 代码审阅 + `test_kernel_matches_autograd` |
| C5 | 同配置重复运行，`dZp` 与 `da` 都位级相等 | 无原子 + 固定归约顺序 | `test_kernel_repeat_bitwise`（5 次） |
| C6 | `need_da=False` 时 `da` 返回 `None`，且**不读 `Zp`**；`dZp` 与 `need_da=True` 位级相等 | `NEED_DA: tl.constexpr` 双特化 | `test_kernel_needs_da_false_keeps_dzp` + 画像（§5 `LDG.E.128 = 0`） |

**C3 是 W5 与 W4 最重要的一处不同**：前向的 `test_block_invariance` 能成立，是因为它**不跨 program 归约**；`da` 必须跨 H 归约，所以 `BLOCK_H` 一变，归约树就变。因此 `da` 的判据只能是"同配置 run-to-run 位级稳定 + 与参考在条件化界内"，**不能**要求 `BLOCK_H` 不变性。

### tk_pad 条款

`combine_backward(..., tk_pad=None)`：默认取 `Zp.shape[0]`；也可以传 **device 张量**（int32）。

- 传张量的理由：pipeline 里 `Zp` 按 capacity 分配，真实长度在 device 标量上（W3 的布局契约），传真实长度能得到更紧的 `pos < tk_pad` 越界保护；
- **硬规则**：传进去的必须是**真实行数**，不得用 capacity。用 capacity 会让越界保护失效——W3 已经踩过一次（"为了优化 D2H 把 capacity 当 tk_pad 导致数据污染"）；
- 代价：每个 program 读一次这个标量（`T` 次冗余 load，全部命中 L2），可忽略但要知道。

### 与 reference 的口径差异

`reference/combine_backward_ref.py` 把 `dY`/`dZp` 统一转 **fp32**（便于对照），kernel 则按契约返回 `Zp.dtype`。所以测试里 dtype 断言只对 kernel 生效（`dZp.dtype == Zp.dtype`），reference 只比数值。这也是 `gradcheck` 只能验"公式"（测试内 fp64 复写）而不能直接验 reference 的原因。

## 3. 形态

```
grid = (T,)                                  # 一个 token 一个 program
tile = [BLOCK_K, BLOCK_H],  BLOCK_K = next_pow2(K)
H 方向: for h in tl.range(0, H, BLOCK_H)      # 升序, 运行期边界
  dY_h = load dY[t, h:h+BH]                   → [BH]
  dZp[pos_k, h:h+BH] = a_k[:,None]*dY_h[None,:]  → store [BK, BH]（各段各写，不累加）
  if NEED_DA: acc += tl.sum(dY_h[None,:]*z, axis=1)   → [BK]
da[t, :] = acc
```

`tl.sum` 的 `axis=1` 是 H（允许）；`axis=0` 是 K（**禁止**，那是对 K 维归约）。

## 4. 流量账

| 模式 | 读 | 写 | 合计 |
| --- | ---: | ---: | ---: |
| `need_da=True` | `T·K·H`（Zp）+ `T·H`（dY） | `T·K·H` | 2·TKH + TH ≈ **570 MB** |
| `need_da=False` | 仅 `T·H` | `T·K·H` | TKH + TH ≈ **285 MB** |

（`T=8192, K=8, H=2048, bf16`）下界 = 字节 / 该机顺序 copy 标尺：4090（920 GB/s）≈ **0.62 / 0.31 ms**；A40（696 GB/s）≈ **0.82 / 0.41 ms**。

`need_da=False` 不比 `True` 便宜一半是正常的：`dZp` 的写就占 268 MB。

## 5. 编制期事实（可复现，与负载无关）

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
2. **`need_da=False` 时 `LDG.E.128 = 0`** —— 编译器把整条 `Zp` 读消掉了（不是"算了再丢"）。这是 C6 "省读"的结构证据，比位级测试强；
3. **`smem ≠ 0` 的来源是 `tl.sum(..., axis=1)`**：跨线程归约需要 scratch。`need_da=False` 在 `BH=128/w=8` 时 `smem = 0`（没有归约就没有 scratch），反向印证了这一点。

## 6. 数值与重复性（已取得）

- `tests/test_combine_backward.py`：**23 passed**（14 条参考 + 9 条 kernel）；
- 覆盖 `(T,K,H) ∈ {(1,2,3), (37,5,2047), (256,8,128)}` × `{bf16, fp32}`，`H=2047` 覆盖非 2 的幂；
- 容差用条件化界：`da` 用 `(H·eps32 + eps_out)·Σ|dY·z|·4`，`dZp` 用 `(2·eps32 + eps_out)·|a·dY|·4`；
- 重复性：`dZp` 与 `da` 连跑 5 次位级相等；
- 手算核对（`T=2,K=2,H=4`，`pos=[[1,0],[3,2]]`）：`dZp` 四行与 `da=[[26,10],[116,84]]` 全等。

## 7. 未取得

- **计时**：实验室四张 A40 当前 39–100% 占用、40 GB+ 显存，测不了。§4 的下界留着，等空闲窗口补；
- **ncu**：`need_da` 两种模式下 `dram__bytes_read.sum` 应差 ≈ 268 MB，这是"省读"的第二重证据，同样待窗口；
- `need_dzp` 开关（只有 `a` 需要梯度时省掉 268 MB 的写）与 `torch.autograd.Function` 封装：**W5 剩余部分**，见任务分解。

## 8. 相关

- 参考实现：`reference/combine_backward_ref.py`（autograd / 闭式 / float64 oracle）
- 判据：`tests/test_combine_backward.py`
- kernel：`ops/triton/combine_backward.py`
- 前向契约：`docs/determinism.md` §15；实验台账：`docs/experiments.md`
