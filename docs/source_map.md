# MoE 源码地图：vLLM 0.31.0 / OLMoE

> 状态：W1 接入侦察记录（初版）。  
> 依据：服务器实际安装的 vLLM + 2026-11-05 trace。

## 版本

| 项 | 值 |
| --- | --- |
| vLLM | 0.31.0+cu129 |
| PyTorch | 2.13.0+cu129 |
| Python | 3.12.13 |
| GPU | NVIDIA A40 46068 MiB |
| 驱动 | 570.172.08 |
| 模型 | `allenai/OLMoE-1B-7B-0924` |
| 模型快照 | `6d84c48581ece794365f2b8e9cfb043c68ade9c5` |

## 实际路径

```text
OlmoeMoE.forward                    models/olmoe.py:106
  → FusedMoEFactory                 fused_moe/layer.py:88
  → FusedMoEKernel.apply            fused_moe/modular_kernel.py:1718
  → MoEPrepareAndFinalizeNoDPEPModular.prepare
                                     prepare_finalize/no_dp_ep.py:62
  → TritonExperts.apply             experts/triton_moe.py:243
  → MoEPrepareAndFinalizeNoDPEPModular.finalize
                                     prepare_finalize/no_dp_ep.py:85
  → TopKWeightAndReduceNoOP.apply   topk_weight_and_reduce.py:51
```

## 执行证据

| 符号 | 文件:行号 | count |
| --- | --- | ---: |
| `OlmoeMoE.forward` | `models/olmoe.py:106` | 16 |
| `MoEPrepareAndFinalizeNoDPEPModular.prepare` | `no_dp_ep.py:62` | 12 |
| `TritonExperts.apply` | `triton_moe.py:243` | 12 |
| `MoEPrepareAndFinalizeNoDPEPModular.finalize` | `no_dp_ep.py:85` | 12 |
| `TopKWeightAndReduceNoOP.apply` | `topk_weight_and_reduce.py:51` | 12 |
| `moe_permute` | `moe_permute_unpermute.py:183` | 0 |
| `moe_unpermute` | `moe_permute_unpermute.py:328` | 0 |
| `moe_prepare_scatter` | `moe_permute_unpermute.py:110` | 0 |

## 关键结论

- 当前路径是 `MoEPrepareAndFinalizeNoDPEPModular` + `TritonExperts`。
- `TritonExperts.finalize_weight_and_reduce_impl()` 返回 `TopKWeightAndReduceNoOP`。
- `NoOP` 注释明确：fused experts 输出已经完成加权和 K 维归约。
- `moe_permute_unpermute.py` 存在，但当前路径不执行。

## 待核对

- `OlmoeMoE.forward` 16 次，`TritonExperts.apply` 12 次；确认差异来自 compile/CUDA Graph 还是层路径。

## 可替换边界候选

1. 自定义/包装 `TritonExperts.apply`
2. `MoEPrepareAndFinalizeNoDPEPModular.prepare/finalize`
3. `OlmoeMoE.forward` 层 adapter
4. 强制 `--moe-backend batched_triton`，验证是否存在 `moe_permute` 路径  
   - 已尝试：当前 vLLM 0.31.0 初始化失败，`BatchedTritonExperts.__init__()` 缺少 `max_num_tokens`/`num_dispatchers`，暂不可用。
