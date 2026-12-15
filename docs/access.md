# W1 接入侦察记录：vLLM / OLMoE

> 状态：W1 接入侦察记录（已于 W7 2026-12-15 闭环，完整接入报告见 `docs/vllm_integration.md`）。  
> 目标：确认真实 MoE 路径和可替换边界，避免在死分支上做集成。

## 环境

- server25，A40 46068 MiB，驱动 570.172.08
- vLLM 0.31.0+cu129，PyTorch 2.13.0+cu129，Python 3.12.13
- 模型：`allenai/OLMoE-1B-7B-0924`
- 模型快照：`6d84c48581ece794365f2b8e9cfb043c68ade9c5`

## 证据

run：`20261105_163558`

| 项 | 值 |
| --- | --- |
| GPU | GPU0，baseline 569 MiB |
| loaded | 39501 MiB |
| 请求 | `The capital of France is`，max_tokens=16，temperature=0 |
| TTFT | 68.7 ms |
| total | 144.4 ms |
| path_found | true |

Counts：

```text
olmoe.OlmoeMoE.forward:             16
no_dp_ep.prepare:                   12
triton_moe.TritonExperts.apply:     12
no_dp_ep.finalize:                  12
topk_noop.apply:                    12
moe_permute:                         0
moe_unpermute:                       0
moe_prepare_scatter:                 0
```

Backend：

```text
Using TRITON Unquantized MoE backend
Using MoEPrepareAndFinalizeNoDPEPModular
Using TritonExperts MoE backend
```

## 结论

- 实际路径：`OlmoeMoE.forward → MoEPrepareAndFinalizeNoDPEPModular → TritonExperts.apply → finalize → TopKWeightAndReduceNoOP`。
- 加权和归约已融合在 `TritonExperts.apply` 内。
- `moe_permute_unpermute.py` 不是当前路径，不能作为 W7 接入点。
- 项目可继续推进；W7 优先自定义 Experts，fallback 为 `OlmoeMoE.forward` layer adapter。

## 与原计划的差异

| 项 | 原计划 | 实际 |
| --- | --- | --- |
| 接入点 | 替换 `moe_permute_unpermute.py` | `MoEPrepareAndFinalizeNoDPEPModular` + `TritonExperts` |
| permutation/combine | 独立步骤 | 融合在 `TritonExperts.apply` |
| W7 工作量 | 18 h 手写，较可控 | 可能超 18 h，需自定义 experts 或 layer adapter |
| 确定性测试 | 隔离 combine 算子 | 隔离算子仍有效；真实路径需 experts/layer 级证据 |
| 性能 A/B | 替换 helper | 自定义路径 vs 融合 TritonExperts，可能失去融合 |
| 备用后端 | 未指定 | `batched_triton` 在当前 vLLM 上初始化失败 |

核心 W1–W6 目标不变；W7 风险上升，需要 W9/W10 缓冲。

## 接入决策

1. `batched_triton` 已验证失败：`BatchedTritonExperts.__init__()` 缺少 `max_num_tokens`/`num_dispatchers`，不继续。
2. W7 首选：自定义 Experts（包装/替换 `TritonExperts`），让专家 GEMM 输出未加权 `(T,K,H)`，再接自己的 deterministic combine。
3. fallback：若 W7 时间不足，退到 `OlmoeMoE.forward` layer adapter。
4. 选择原因：自定义 Experts 更贴近真实路径，能保留未加权专家输出；难度更高，W7 开始时按剩余时间冻结。
5. 边界确认前，不声称已完成 vLLM 接入。

## 限制

- 单请求、单 prompt，不能作为性能结论。
- 共享 GPU，未严格证明独占。
- 尚未做 baseline 确定性测试。
- `forward=16` vs `experts.apply=12` 待核对。

## 产物

```text
logs/moe_trace_20261105_163558.json
logs/moe_trace/20261105_163558/trace_*.json
logs/olmoe_trace_20261105_163558.log
```

---

## W7 接入闭环与悬念结案（2026-12-15）

1. **W1 遗留悬念 `forward=16` vs `experts.apply=12` 已彻底破案**：
   - `vLLM 0.31.0` 默认开启 `enforce_eager=False`（`torch.compile`），`vllm/model_executor/layers/fused_moe/runner/moe_runner.py` 通过 `direct_register_custom_op(..., fake_impl=_moe_forward_fake)` 注册 MoE 算子，使 Dynamo 在符号追踪期一次性走完 16 层 `OlmoeMoE.forward`（记录 16 次）而不进入 `TritonExperts.apply`；
   - 随后进入真实执行期时，每层调用依次触发 4 个被 hook 的子函数（`prepare / TritonExperts.apply / finalize / topk_noop.apply`）；由于 W1 侦察脚本 `tools/moe_trace_plugin/moe_trace_plugin.py` 存在 `_CALLS_SINCE_DUMP >= 64` 的截断阈值，恰好在执行完第 12 层时累计 `16 + 12 × 4 = 64` 次调用并提前落盘，造成 `16 vs 12` 错觉。
   - 在 W7 `enforce_eager=True` 实测中，16 层单步调用严格为 **`16 / 16`**（24 步共 `384 = 16 × 24`）。
2. **最终接入方案已双路径落盘**：
   - 完整实现并验证了 **路径 A2（`mode="fast"`：`DeterministicCombineTritonExperts`）** 与 **路径 B（`mode="full"`：`CustomFullTritonExperts` 全链路自研算子）**，通过双模块零侵入 hook 接入 `vLLM 0.31.0` + `allenai/OLMoE-1B-7B-0924`；
   - 两条路径均已通过 `enforce_eager=True` 与 `enforce_eager=False`（`torch.compile + CUDA Graph`）端到端三路验证，且 `fast` 与 `full` 全程位级一致（`max_lp_diff = 0.000e+00`），详见 `docs/vllm_integration.md`。
