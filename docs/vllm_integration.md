# W7 真实推理引擎接入：vLLM 0.31.0 × OLMoE-1B-7B-0924

> 状态：W7 完成（2026-12-15）。  
> 目标：在不修改 `.venv` 内 vLLM 安装包源码的前提下，将 W3–W6 自研 MoE 算子接入 `vLLM 0.31.0+cu129` 的 `allenai/OLMoE-1B-7B-0924` 真实执行路径，完成单层数值/确定性/零拷贝验证及端到端 Eager + `torch.compile / CUDA Graph` 三路实测。

---

## 1. 接入架构：双路径零侵入 Adapter

### 1.1 运行时双模块 Hook 机制

在 `vLLM 0.31.0` 中，`OLMoE-1B-7B-0924`（16 层，每层 `E=64, K=8, H=2048, I=1024, renormalize=False`）走未量化 BF16 路径：

```text
OlmoeMoE.forward
  └─ UnquantizedFusedMoEMethod.create_weights / process_weights_after_loading
       └─ make_unquantized_moe_kernel(...)
            └─ FusedMoEKernel(
                   prepare_finalize = MoEPrepareAndFinalizeNoDPEPModular,
                   fused_experts    = TritonExperts   <-- 替换边界
               )
```

由于 `unquantized_fused_moe_method.py` 以**按值导入**方式引用 `make_unquantized_moe_kernel`，`adapters/vllm_moe_adapter.py` 通过 `install_adapter(mode="fast" | "full")` / `uninstall_adapter()` 同时热替换并可逆恢复两处绑定：
- `vllm.model_executor.layers.fused_moe.oracle.unquantized.make_unquantized_moe_kernel`
- `vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method.make_unquantized_moe_kernel`

所有替换统计与层调用计数均由 `get_adapter_stats()` / `reset_adapter_stats()` 统一记录（`mode / patched_count / call_count / prefill_calls / decode_calls`），杜绝“掉进死分支”的假绿。

### 1.2 两条互补接入路径（同一套 Adapter 开关）

| 维度 | 路径 A2：`mode="fast"`（`DeterministicCombineTritonExperts`） | 路径 B：`mode="full"`（`CustomFullTritonExperts`） |
| --- | --- | --- |
| **基类与替换范围** | 继承 `TritonExperts`（窄边界替换归约） | 直接继承 `mk.FusedMoEExpertsModular`（全链路同级后端） |
| **执行流水线** | 复用 vLLM 调优 GEMM1 + SiLU&Mul + 未加权 GEMM2 → 自研 `combine_contiguous` 原地写入 `output` | `build_gpu_layout` → `permute_rows(out=Xp, tk_pad_tensor=layout.tk_pad)` → `grouped_gemm_fwd(w1.T)` → `self.activation` → `grouped_gemm_fwd(w2.T)` → `combine_tokens_v2(Y=output)` |
| **防重复加权机制** | 重写 `apply()` 向 `super().apply()` 强制传 `apply_router_weight_on_input=True`，使 GEMM2 跳过 `mul_routed_weights`；在 `moe_sum()` 内依据原始旗标决定是否传入 `topk_weights` | 由 `combine_tokens_v2` 统一控制加权：`apply_router_weight_on_input=True` 时传全 1 权重，`False` 时传 `topk_weights` |
| **权重与激活复用** | 完全复用 `TritonExperts` workspace | `w1.transpose(1, 2)` / `w2.transpose(1, 2)` 零拷贝透传给 `grouped_gemm_fwd`；按静态上界 `M_cap = max_blocks(M, topk, local_E, B) * B` 构造 Ping-Pong 双缓冲（`workspace13` 复用 `Xp / act_out`，`workspace2` 复用 `gate_up / Zp`） |
| **确定性语义** | 固定 K 升序 `tl.static_range` FP32 累加，无原子操作 | 全链路零原子、确定性分组 GEMM + 确定性 K 升序 FP32 合并 |
| **未实现守卫** | `expert_map is not None` 显式抛 `NotImplementedError` | `expert_map` / 非 `SILU` 激活 / 量化缩放均显式抛 `NotImplementedError` |

---

## 2. W7 关键工程排错与系统性修复

1. **零隐式拷贝门禁（`d2h=0, h2d=0, memsets=0`）**：
   - 通过 PyTorch Profiler + Chrome Trace 定位并消除 1 次 D2H（`ops/triton/combine.py::combine_tokens_v2` 默认开启的 `check_pos` Host 侧 `bool(...all())` 断言，改为默认 `False` 并将保护下沉至 kernel `mask`）；
   - 定位并消除 1 次 H2D（`ops/triton/permute.py::permute_rows` 构造 `torch.tensor([tk_pad], device=x.device)`，改为新增可选 `tk_pad_tensor: torch.Tensor | None = None`，热路径直接透传 `layout.tk_pad` 设备端指针，旧接口保持向后兼容）。
2. **Workspace 参数语义修复（消除 64.01 GiB OOM）**：
   - vLLM `workspace_shapes(M, N, K, topk, ...)` 中 `K` 为 `hidden_dim=2048` 而非 `topk=8`，修正 `max_blocks(M, topk, local_num_experts, self.block_size) * self.block_size` 后静态缓冲严格收敛至 `(1088, 2048)`（`T=16`）。
3. **vLLM `topk_ids = -1` 哨兵契约适配（打通 CUDA Graph）**：
   - `enforce_eager=False` 启动阶段，vLLM `profile_cudagraph_memory` 预热会合法传入全 `-1` 的 `topk_ids`（EP 远程专家屏蔽亦同）；
   - 为 `ops/triton/count.py`、`ops/triton/build_perm.py`、`ops/triton/combine.py` 补齐双向值域守卫 `(id >= 0) & (id < E)`、`pos = -1` 显式回写与 `tl.maximum(0, pos_k)` 掩码加载，彻底消除异步 `cudaErrorIllegalAddress`。

---

## 3. 单元测试与隔离验证

全仓回归命令（GPU 独占单卡测试）：

```bash
.venv/bin/python -m pytest tests/ -q
```

结果：**`372 passed`**（其中 `tests/test_vllm_moe_adapter.py` 覆盖 `24` 项专项用例）：
- `combine_contiguous` FP32/BF16 与 FP64 Oracle 对账、原地写入、重复运行与行序重排位级确定性；
- `mode="fast"` 与 `mode="full"` 的 Prefill (`T=37`) / Decode (`T=1`) 同层数值对账（vs `TritonExperts` 原版）、`apply_router_weight_on_input=True`（`K=1`）防重复加权校验；
- 路径 B 重复运行及 token 行序随机打乱还原的位级确定性（`torch.equal`）；
- Profiler 门禁断言 `d2h == 0` 且 `h2d == 0`；
- `topk_ids = -1` 哨兵专项测试（全 `-1` 输出严格全 0 且有限；混合 `-1` 与跳过 `-1` 槽位的 FP64 参考精确对账）；
- `install_adapter / uninstall_adapter` 可逆恢复及未实现特性的 `NotImplementedError` 守卫。

---

## 4. 真实 7B 大模型端到端三路验证（`allenai/OLMoE-1B-7B-0924`）

脚本：`scripts/verify_vllm_olmoe.py`（3 条 prompt，贪心解码 `temperature=0, max_tokens=24`，本地离线快照 `6d84c48581ece794365f2b8e9cfb043c68ade9c5`，硬件：A40 共享机，以下耗时均标 `[非正式]`，正式推理吞吐基准留待 W8 独占 4090 窗口）。

### 4.1 Eager 模式（`enforce_eager=True`）

证据文件：`docs/evidence/w7_olmoe_3way_eager.json`

| 模式 | `patched` | `generate` 期间 `call_count` | 加载耗时 `[非正式]` | 生成耗时 `[非正式]` | vs `vanilla` 文本 / Token 匹配 | vs `vanilla` 首步最大 `logprob` 差 | `fast` vs `full` 一致性 |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `vanilla` | 0 | 0 | 12.98 s | 0.6673 s | 基准 | 0 | — |
| `fast` | 16 | 384（`16 × 24`） | 13.07 s | 0.7062 s | `2/3`（`48/72`） | `0.0522` | **`3/3`（`72/72`），`max_lp_diff = 0.000e+00`** |
| `full` | 16 | 384（`16 × 24`） | 13.90 s | 1.3450 s | `2/3`（`48/72`） | `0.0522` | **`3/3`（`72/72`），`max_lp_diff = 0.000e+00`** |

### 4.2 编译与 CUDA Graph 模式（`enforce_eager=False`, `VLLM_USE_FLASHINFER_SAMPLER=0`）

证据文件：`docs/evidence/w7_olmoe_3way_compiled.json`

| 模式 | `patched` | 加载/图捕获 `call_count` | `generate` 期间 `call_count` | 加载耗时 `[非正式]` | 生成耗时 `[非正式]` | vs `vanilla` 文本 / Token 匹配 | vs `vanilla` 首步最大 `logprob` 差 | `fast` vs `full` 一致性 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `vanilla` | 0 | 0 | 0 | 22.69 s | 0.3182 s | 基准 | 0 | — |
| `fast` | 16 | 592（`prefill=480, decode=112`） | 16（`prefill=16, decode=0`） | 23.72 s | 0.5217 s | `2/3`（`48/72`） | `0.0215` | **`3/3`（`72/72`），`max_lp_diff = 0.000e+00`** |
| `full` | 16 | 592（`prefill=480, decode=112`） | 16（`prefill=16, decode=0`） | 26.27 s | 0.6832 s | `2/3`（`48/72`） | `0.0215` | **`3/3`（`72/72`），`max_lp_diff = 0.000e+00`** |

### 4.3 关键观测与物理解释

1. **`fast` 与 `full` 全程位级一致（`0.000e+00`）**：无论 Eager 还是 `torch.compile + CUDA Graph`，路径 A2（复用 vLLM 融合 GEMM + 自研 `combine_contiguous`）与路径 B（全链路自研重排 + 分组 GEMM + `combine_tokens_v2`）在 16 层 × 72 token 上的所有 `token_ids` 与 `top1_logprobs` **误差严格为 `0.000e+00`**，强力交叉验证了全链路自研算子的数学精度与权重/激活对齐正确性。
2. **为何 Prompt 2 与 `vanilla` 在第 0 步分叉？** Prompt 0、Prompt 1 在 `vanilla / fast / full` 三路上 100% 一致；Prompt 2 首步 top-2 候选概率本就接近（`logprob ≈ -2.65` vs `-2.67`），`vanilla` 在 GEMM2 BF16 epilogue 内乘路由权重，而 `fast` 与 `full` 均在 FP32 内完成加权与确定性 K 升序累加（~0.02–0.05 logprob 舍入差），导致贪心 argmax 越过决策边界——且 `fast` 与 `full` 给出完全一致的连贯续写。
3. **CUDA Graph 真实捕获与原地重放铁证**：在 `enforce_eager=False` 下，`fast` 与 `full` 在 `load` 阶段均被捕获调用 592 次（含 112 次 `T=1` Decode 图捕获），而真正 `generate` 阶段仅触发 16 次 Prefill Python 调用、`decode_calls = 0`——证明所有 Decode step 均在 **CUDA Graph 内原地重放**，零 Python fallback；路径 B 生成延迟从 Eager `1.3450s` 降至 `0.6832s`（`1.97×` `[非正式]`）。
4. **W8 性能攻坚方向明确**：当前 `full`（`0.6832s`）与 `fast`（`0.5217s`）相对 `vanilla`（`0.3182s`）在 Decode 阶段仍有明显差距——根因在于 `T` 较小时（Decode `T=1..8`）显式 `build_gpu_layout + permute_rows + 2×grouped_gemm_fwd + combine` 的多 kernel 发射与读访存开销高于 vLLM 融合单 kernel。W8 将针对性做推理态 Decode/Prefill 专项优化与独占 4090 正式基准。

### 4.4 W8 6-Kernel 融合升级与独占 4090 正式基准

在 W7 打通路径 B（16 kernel/层）后，W8 在 `CustomFullTritonExperts` 中完成了三阶段融合优化（详情与完整表格见 `docs/experiments.md` §5 与 `docs/evidence/w8_4090/FINAL_W8_SUMMARY.md`）：
- **6-Kernel 全融合执行链**：`StaticLayoutWorkspace` + 3-Kernel 零 `memset` Layout（紧致 `min(E, T*K)` 上界，自适应 `eff_b = 16/32/64/128`）→ `grouped_gemm_swiglu_fwd`（融合间接 Gather + Dual-Tile 纯 FP32 SwiGLU，`workspace1/2` 瘦身为 `(M_cap, I)` 与 `(M_cap, H)`）→ `grouped_gemm_fwd`（`GEMM2`）→ `combine_tokens_v2`；
- **BI 环境变量导入顺序硬约束**：开启 `VLLM_BATCH_INVARIANT=1` 时，必须在 Python `import vllm`（含 `import adapters.vllm_moe_adapter`）**之前**同时设置 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，否则 vLLM 注意力后端会在 import 时静态绑定至非断点图路径（`attention_in_graph=16`），导致跨 batch 漂移；正确绑定后（`attention_in_graph=0`, `16 breaks`）在 512 个响应位置上严格 `0.0` 漂移；
- **独占 RTX 4090 7B 端到端结果**：`BI=0` 下 Decode 基本打平 `vanilla`（`-0.27% / -2.21%`）、**Prefill 反超 `+14.36%`**；`BI=1` 下同等 `0.0` 漂移 **Decode 反超官方 BI `+23.37%`（B1）与 `+48.85%`（B8）**。

---

## 5. 复现命令

```bash
# 1. 全仓单元测试（372 passed）
.venv/bin/python -m pytest tests/ -q

# 2. 真实 7B OLMoE 三路 Eager 验证
PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --all --enforce-eager --out-json docs/evidence/w7_olmoe_3way_eager.json

# 3. 真实 7B OLMoE 三路 torch.compile + CUDA Graph 验证
VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=. .venv/bin/python scripts/verify_vllm_olmoe.py --all --no-enforce-eager --out-json docs/evidence/w7_olmoe_3way_compiled.json
```
