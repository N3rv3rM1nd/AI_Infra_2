import torch
import inspect

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
import vllm.model_executor.layers.fused_moe.oracle.unquantized as _unquantized_oracle
import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _unquantized_method
from ops.triton.combine import combine_contiguous

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from ops.triton.pipeline import StaticLayoutWorkspace, build_gpu_layout, build_gpu_layout_fast
from ops.triton.scan_align import max_blocks
from ops.triton.permute import permute_rows
from ops.triton.grouped_gemm import grouped_gemm_fwd, grouped_gemm_swiglu_fwd
from ops.triton.combine import combine_tokens_v2
from ops.triton.scan_align import max_blocks

_ORIG_MAKE_KERNEL = None
_STATS = {"mode": None, "patched_count": 0, "call_count": 0, 
          "prefill_calls": 0, "decode_calls": 0}

_BACKUP: dict[tuple[object, str], object] = {}
_CURRENT_MODE: str | None = None
_PATCH_TARGETS = [
    (_unquantized_oracle, "make_unquantized_moe_kernel"),
    (_unquantized_method, "make_unquantized_moe_kernel"),
]

def get_adapter_stats() -> dict:
    return {
        "mode": _STATS["mode"],
        "patched_count": _STATS["patched_count"],
        "call_count": _STATS["call_count"],
        "decode_calls": _STATS["decode_calls"],
        "prefill_calls": _STATS["prefill_calls"],
    }

def reset_adapter_stats() -> None:
    global _STATS
    _STATS = {"mode": None, "patched_count": 0, "call_count": 0, 
               "prefill_calls": 0, "decode_calls": 0}

class DeterministicCombineTritonExperts(TritonExperts):
    """使用combine_contiguous()原地写入output代替原本实现"""
    def __init__(self, *args, **kwargs): # 通用参数解析比config更鲁棒
        super().__init__(*args, **kwargs)
        self._orig_apply_on_input = None
        self._pending_topk_weights = None

    def apply( # 固定版本下直接复用父类传参 面向多个版本的情况下用inspect.signature()捕获参数
               # 用.index解析要保存参数位置 会增加一部分dict存储开销
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: str,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        """复用父类apply 记录下后面moe_sum要用到的参数"""
        self._orig_apply_on_input = apply_router_weight_on_input
        self._pending_topk_weights = topk_weights
        try:
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                True,  # 强制改写为 True
            )
        finally:
            # 清理废弃数据
            self._orig_apply_on_input = None
            self._pending_topk_weights = None
    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None, # 既然已经在上面记录在self中为何还要保留传参入口
        expert_map: torch.Tensor | None = None, # 为了兼容父类apply中的操作？
    ):
        """挂载combine_contiguous()算子地方"""
        _STATS["call_count"] += 1
        if input.shape[0] == 1:
            _STATS["decode_calls"] += 1
        elif input.shape[0] > 1:
            _STATS["prefill_calls"] += 1
        if expert_map is not None:
            raise NotImplementedError("expert_map is not supported in single-GPU adapter")

        a = None if self._orig_apply_on_input else self._pending_topk_weights
        combine_contiguous(input, a=a, Y=output)

def install_adapter(mode: str = "fast"):
    """安装"""
    global _CURRENT_MODE

    if mode not in ("fast", "full"):
        raise ValueError(f"Unsupported mode: {mode}")

    if _BACKUP: # 挂载过无需重复挂载只用更新mode
        _CURRENT_MODE = mode
        _STATS["mode"] = mode
        return

    orig_fn = _unquantized_oracle.make_unquantized_moe_kernel
    sig = inspect.signature(orig_fn)

    def _wrapped_make_engine(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        if bound.arguments.get("experts_cls") is TritonExperts: 
            if _CURRENT_MODE == "fast":
                bound.arguments["experts_cls"] = DeterministicCombineTritonExperts
                _STATS["patched_count"] += 1
            elif _CURRENT_MODE == "full":
                bound.arguments["experts_cls"] = CustomFullTritonExperts
                _STATS["patched_count"] += 1
        return orig_fn(*bound.args, **bound.kwargs)

    for mod, attr in _PATCH_TARGETS:
        _BACKUP[(mod, attr)] = getattr(mod, attr)
        setattr(mod, attr, _wrapped_make_engine)

    _CURRENT_MODE = mode
    _STATS["mode"] = mode

def uninstall_adapter() -> None:
    """卸载恢复模块"""
    global _CURRENT_MODE

    if not _BACKUP:
        return

    for (mod, attr), orig_fn in _BACKUP.items():
        setattr(mod, attr, orig_fn)
    _BACKUP.clear()

    _CURRENT_MODE = None
    _STATS["mode"] = None


class CustomFullTritonExperts(mk.FusedMoEExpertsModular):
    """替换vllm中TritonExperts全链路计算 mode=full"""
    def __init__(self, moe_config, quant_config, block_size: int = 16):
        super().__init__(moe_config, quant_config)
        self.block_size = block_size
        self._layout_ws = StaticLayoutWorkspace()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        """只支持门控SILU"""
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation) -> bool:
        """只支持门控SILU"""
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config):
        """不支持专家并行"""
        return not moe_parallel_config.use_ep

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        """归约在算子中完成"""
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """区别于TritonExperts中计算workspace"""
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        # 上游M_cap计算是按照乘以self.block_size来的？ 对齐
        # 直接导入scan_align中函数来计算？
        # 1221 配合下游动态选择配置
        ws_b = max(self.block_size, 128 if M >= 640 else (64 if M > 96 else (32 if M > 32 else 16)))
        max_m_cap = max_blocks(M, topk, local_num_experts, ws_b) * ws_b

        workspace1 = (max_m_cap, activation_out_dim)
        workspace2 = (max_m_cap, K)
        output = (M, K)
        return (workspace1, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        """复用TritonExperts函数签名 内部走我们自己的算子"""
        
        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert hidden_states.dim() == 2
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
        assert hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ]
        # 明确未实现功能
        if expert_map is not None:
            raise NotImplementedError(
                f"未实现ep多卡并行"
            )
        
        if activation != MoEActivation.SILU:
            raise NotImplementedError(
                f"未实现SILU以外的门控"
            )
        
        if a1q_scale is not None or a2_scale is not None:
            raise NotImplementedError(
                f"未实现GEMM量化缩放"
            )

        # 状态记录
        # N = 2 * I
        E, T, N, H, top_k_num = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        I = self.adjust_N_for_activation(N, activation)

        # debug CUDA graph 越界
        # print(f"[DEBUG full] T={T} E={E} K={top_k_num} H={H} I={I} capturing={torch.cuda.is_current_stream_capturing()} " 
        #         f"ws13={tuple(workspace13.shape)} ws2={tuple(workspace2.shape)} tid_dtype={topk_ids.dtype}", 
        #         flush=True)
        # if not torch.cuda.is_current_stream_capturing():
        #     print(f"  tid min={topk_ids.min().item()} max={topk_ids.max().item()}", flush=True)
        
    
        _STATS["call_count"] += 1
        if T == 1:
            _STATS["decode_calls"] += 1
        elif T > 1:
            _STATS["prefill_calls"] += 1

        eff_b = 16 if T <= 32 else (32 if T <= 96 else (64 if T < 640 else 128))
        layout = build_gpu_layout_fast(topk_ids, eff_b, E, ws=self._layout_ws)
        M_cap = layout.perm.shape[0]
        
        act_out = workspace13.view(-1)[: M_cap * I].view(M_cap, I)
        grouped_gemm_swiglu_fwd(hidden_states, w1.transpose(1, 2), layout.block_to_expert,
                                layout.tk_pad, layout.block_size,
                                c=act_out, perm=layout.perm, top_k=top_k_num)

        Zp = workspace2.view(-1)[: M_cap * H].view(M_cap, H)
        grouped_gemm_fwd(act_out, w2.transpose(1, 2), layout.block_to_expert, 
                         layout.tk_pad, layout.block_size, c=Zp)

        if apply_router_weight_on_input: 
            weights = torch.ones_like(topk_weights)
        else:
            weights = topk_weights

        combine_tokens_v2(Zp, layout.pos, weights, Y=output)
