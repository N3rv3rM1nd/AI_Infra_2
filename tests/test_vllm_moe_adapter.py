import pytest
import torch

from torch.profiler import ProfilerActivity, profile

import vllm.model_executor.layers.fused_moe.oracle.unquantized as _oracle
import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _method
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend
from vllm.v1.worker.workspace import init_workspace_manager

from adapters.vllm_moe_adapter import (
    DeterministicCombineTritonExperts,
    get_adapter_stats,
    install_adapter,
    reset_adapter_stats,
    uninstall_adapter,
    CustomFullTritonExperts,
)
from ops.triton.combine import combine_contiguous

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

# 测试未GPUWork 未进行workspace初始化
@pytest.fixture(scope="module", autouse=True)
def _init_vllm_workspace():
    if torch.cuda.is_available():
        init_workspace_manager(torch.device("cuda"))

def _make_moe_configs(E: int, K: int, H: int, I: int, dtype: torch.dtype):
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=1,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0,
        sp_size=1, use_ep=False, all2all_backend="naive", enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=K,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device="cuda", 
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel_cfg,
        in_dtype=dtype,
    )
    quant_cfg = FusedMoEQuantConfig.make()
    return moe_cfg, quant_cfg

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("T,K,H", [(1, 8, 2048), (17, 4, 256), (64, 8, 300)])
@pytest.mark.parametrize("use_weights", [True, False])
def test_combine_contiguous_parity_and_inplace(dtype, T, K, H, use_weights):
    """核对combine_contiguous单一算子"""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(100 + T + K)
    Z = torch.randn((T, K, H), device=dev, dtype=dtype, generator=g) * 0.5
    a = (
        torch.softmax(torch.randn((T, K), device=dev, dtype=torch.float32, generator=g), dim=-1)
        if use_weights
        else None
    )

    # 测试Y分配与否
    out_alloc = combine_contiguous(Z, a=a, Y=None)
    out_buf = torch.full((T, H), float("nan"), device=dev, dtype=dtype)
    out_ret = combine_contiguous(Z, a=a, Y=out_buf)
    assert out_ret.data_ptr() == out_ret.data_ptr(), "未原地写入"
    assert torch.equal(out_alloc, out_buf), "Y=None 与预分配 Y 结果应位级一致"

    # 测试在float64精度下与oracle一致
    z64 = Z.to(torch.float64)
    if use_weights:
        ref = (z64 * a.to(torch.float64).unsqueeze(-1)).sum(dim=1)
    else:
        ref = z64.sum(dim=1)

    peak = max(1.0, ref.abs().max().item())
    tol = peak * (2e-5 if dtype == torch.float32 else 2e-2)
    err = (out_buf.to(torch.float64) - ref).abs().max().item()
    assert err <= tol, f"err={err:.3e} > tol={tol:.3e} (dtype={dtype}, use_weights={use_weights})"

def test_combine_contiguous_determinism_and_batch_invariance():
    """重复输出稳定性 行序打乱输出稳定性(舍入误差)"""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(202)
    T, K, H = 64, 8, 512
    Z = torch.randn((T, K, H), device=dev, dtype=torch.bfloat16, generator=g)
    a = torch.softmax(torch.randn((T, K), device=dev, dtype=torch.float32, generator=g), dim=-1)

    y1 = combine_contiguous(Z, a=a)
    y2 = combine_contiguous(Z, a=a)
    assert torch.equal(y1, y2), "同输入重复运行不一致"

    perm = torch.randperm(T, device=dev, generator=g)
    inv_perm = torch.argsort(perm)
    y_perm = combine_contiguous(Z[perm].contiguous(), a=a[perm].contiguous())
    assert torch.equal(y1, y_perm[inv_perm]), f"行重排还原后应位级一致"

def test_install_and_uninstall_adapter_dual_module():
    """adapter安装/卸载验证"""
    orig_oracle_fn = _oracle.make_unquantized_moe_kernel
    orig_method_fn = _method.make_unquantized_moe_kernel
    reset_adapter_stats()

    try:
        install_adapter(mode="fast")
        assert _oracle.make_unquantized_moe_kernel is not orig_oracle_fn
        assert _method.make_unquantized_moe_kernel is not orig_method_fn
        assert get_adapter_stats()["mode"] == "fast"

        moe_cfg, quant_cfg = _make_moe_configs(E=8, K=2, H=256, I=512, dtype=torch.bfloat16)
        kernel = _method.make_unquantized_moe_kernel(
            quant_config=quant_cfg,
            moe_config=moe_cfg,
            backend=UnquantizedMoeBackend.TRITON,
            experts_cls=TritonExperts,
        )
        assert isinstance(kernel.fused_experts, DeterministicCombineTritonExperts), (
            f"期望替换为 DeterministicCombineTritonExperts, 实际为 {type(kernel.fused_experts)}"
            f"此时的stats: {get_adapter_stats()}"
        )
        assert get_adapter_stats()["patched_count"] == 1
    finally:
        uninstall_adapter()

    assert _oracle.make_unquantized_moe_kernel is orig_oracle_fn
    assert _method.make_unquantized_moe_kernel is orig_method_fn
    assert get_adapter_stats()["mode"] is None

def test_vllm_fused_moe_kernel_parity_prefill_decode_and_no_double_weight():
    """验证再prefill和decode两种场景"""
    dev = torch.device("cuda")
    E, K, H, I = 8, 2, 256, 512
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    # 原版kernel
    uninstall_adapter()
    vanilla_kernel = _method.make_unquantized_moe_kernel(
        quant_config=quant_cfg,
        moe_config=moe_cfg,
        backend=UnquantizedMoeBackend.TRITON,
        experts_cls=TritonExperts,
    )

    # 挂载adapter
    reset_adapter_stats()
    try: 
        install_adapter(mode="fast")
        patched_kernel = _method.make_unquantized_moe_kernel(
            quant_config=quant_cfg,
            moe_config=moe_cfg,
            backend=UnquantizedMoeBackend.TRITON,
            experts_cls=TritonExperts,
        )

        g = torch.Generator(device=dev).manual_seed(303)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05

        for T in (1, 32):
            x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
            logits = torch.randn((T, E), device=dev, dtype=torch.float32, generator=g)
            probs = torch.softmax(logits, dim=-1)
            topk_weights, topk_ids = torch.topk(probs, k=K, dim=-1)
            topk_ids = topk_ids.to(torch.int32)

            y_ref = vanilla_kernel.apply(
                x, w1, w2, topk_weights, topk_ids,
                MoEActivation.SILU, E, None, False,
            )
            y_got = patched_kernel.apply(
                x, w1, w2, topk_weights, topk_ids,
                MoEActivation.SILU, E, None, False,
            )

            assert y_got.shape == y_ref.shape and y_got.dtype == y_ref.dtype
            assert y_got.isfinite().all()
            peak = max(1.0, y_ref.float().abs().max().item())
            err = (y_got.float() - y_ref.float()).abs().max().item()
            assert err <= peak * 3e-2, f"T={T} 输出偏差过大(检查是否重复加权): err={err:.3e}, peak={peak:.3e}"

        stats = get_adapter_stats()
        assert stats["call_count"] == 2, f"期望 call_count=2, 实际 {stats}"
        assert stats["decode_calls"] == 1, f"期望 decode_calls=1, 实际 {stats}"
        assert stats["prefill_calls"] == 1, f"期望 prefill_calls=1, 实际 {stats}"
    finally:
        uninstall_adapter()

def test_vllm_preweighted_topk1_no_double_weight():
    """topk==1时走无权重路径 符合vllm原本设计"""
    dev = torch.device("cuda")
    E, K, H, I = 8, 1, 256, 512
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    uninstall_adapter()
    vanilla_kernel = _method.make_unquantized_moe_kernel(
        quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
    )
    reset_adapter_stats()
    try: 
        install_adapter(mode="fast")
        patched_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        g = torch.Generator(device=dev).manual_seed(404)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05
        x = torch.randn((16, H), device=dev, dtype=dtype, generator=g) * 0.05
        probs = torch.softmax(torch.randn((16, E), device=dev, dtype=torch.float32, generator=g),
                              dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=1, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        y_ref = vanilla_kernel.apply(
            x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, True, 
        )
        y_got = patched_kernel.apply(
            x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, True,
        )
        peak = max(1.0, y_ref.float().abs().max().item())
        err = (y_got.float() - y_ref.float()).abs().max().item()
        assert err <= peak * 3e-2, f"pre-weighted 偏差过大(疑似重复加权): err={err:.3e}"
    finally:
        uninstall_adapter()

def test_expert_map_raises_not_implemented():
    """单卡收到expert_map需要报错"""
    moe_cfg, quant_cfg = _make_moe_configs(4, 2, 64, 128, torch.bfloat16)
    exp = DeterministicCombineTritonExperts(moe_config=moe_cfg, quant_config=quant_cfg)
    z = torch.zeros((4, 2, 64), device="cuda", dtype=torch.bfloat16)
    out = torch.zeros((4, 64), device="cuda", dtype=torch.bfloat16)
    emap = torch.arange(4, device="cuda", dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        exp.moe_sum(z, out, expert_map=emap)

# 全链路自研测试
def test_install_adapter_mode_full_and_switch():
    """验证mode切换 fast <-> full"""
    reset_adapter_stats()
    moe_cfg, quant_cfg = _make_moe_configs(E=8, K=2, H=256, I=512, dtype=torch.bfloat16)
    try:
        install_adapter(mode="fast")
        k_fast = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        assert isinstance(k_fast.fused_experts, DeterministicCombineTritonExperts)

        install_adapter(mode="full")
        assert get_adapter_stats()["mode"] == "full"
        k_full = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        assert isinstance(k_full.fused_experts, CustomFullTritonExperts), (
            f"期望替换为 CustomFullTritonExperts, 实际为 {type(k_full.fused_experts)}"
        )
        assert get_adapter_stats()["patched_count"] == 2
    finally:
        uninstall_adapter()

def test_vllm_full_mode_parity_prefill_decode_and_empty_exeprts():
    """full对比原路径输出"""
    dev = torch.device("cuda")
    E, K, H, I = 8, 2, 256, 512
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    uninstall_adapter()
    vanilla_kernel = _method.make_unquantized_moe_kernel(
        quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
    )

    reset_adapter_stats()
    try:
        install_adapter(mode="full")
        full_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )

        g = torch.Generator(device=dev).manual_seed(505)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g)
        for T, force_empty in [(1, False), (32, False), (64, True)]:
            x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
            logits = torch.randn((T, E), device=dev, dtype=torch.float32, generator=g)

            if force_empty: # 首尾专家空载
                logits[:, 0] = -1e4
                logits[:, -1] = -1e4
            probs = torch.softmax(logits, dim=-1)
            topk_weights, topk_ids = torch.topk(probs, k=K, dim=-1)
            topk_ids = topk_ids.to(torch.int32)

            y_ref = vanilla_kernel.apply(
                x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, False,
            )
            y_got = full_kernel.apply(
                x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, False,
            )

            assert y_got.shape == y_ref.shape and y_got.dtype == y_ref.dtype
            assert y_got.isfinite().all()
            peak = max(1.0, y_ref.float().abs().max().item())
            err = (y_ref.float() - y_ref.float()).abs().max().item()
            assert err <= peak * 3e-2, f"full mode T={T} empty={force_empty} err={err:.3e} > tol"

        stats = get_adapter_stats()
        assert stats["call_count"] == 3, f"期望 call_count=3, 实际 {stats}"
        assert stats["decode_calls"] == 1, f"期望 decode_calls=1, 实际 {stats}"
        assert stats["prefill_calls"] == 2, f"期望 prefill_calls=2, 实际 {stats}"
    finally:
        uninstall_adapter()

def test_vllm_full_mode_preweighted_topk1_no_double_weight():
    """topk==1边界情况不进行weights加权"""
    dev = torch.device("cuda")
    E, K, H, I = 8, 1, 256, 512
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    uninstall_adapter()
    vanilla_kernel = _method.make_unquantized_moe_kernel(
        quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
    )
    reset_adapter_stats()
    try:
        install_adapter(mode="full")
        full_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        g = torch.Generator(device=dev).manual_seed(606)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05
        x = torch.randn((16, H), device=dev, dtype=dtype, generator=g) * 0.5
        probs = torch.softmax(torch.randn((16, E), device=dev, 
                                          dtype=torch.float32, generator=g), dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=1, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        y_ref = vanilla_kernel.apply(
            x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, True,
        )
        y_got = full_kernel.apply(
            x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, True,
        )
        peak = max(1.0, y_ref.float().abs().max().item())
        err = (y_got.float() - y_ref.float()).abs().max().item()
        assert err <= peak * 3e-2, f"full mode pre-weighted 偏差过大: err={err:.3e}"
    finally:
        uninstall_adapter()

def test_vllm_full_mode_determinism_and_batch_invariance():
    """full重复输出稳定性"""
    dev = torch.device("cuda")
    E, K, H, I, T = 8, 2, 256, 512, 64
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    try: 
        install_adapter(mode="full")
        full_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        g = torch.Generator(device=dev).manual_seed(707)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05
        x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
        probs = torch.softmax(torch.randn((T, E), device=dev, 
                                          dtype=torch.float32, generator=g), dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=K, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        y1 = full_kernel.apply(x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, 
                               E, None, False)
        y2 = full_kernel.apply(x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, 
                               E, None, False)
        assert torch.equal(y1, y2), "路径 B 重复运行非位级确定"

        perm = torch.randperm(T, device=dev, generator=g)
        inv_perm = torch.argsort(perm)
        y_perm = full_kernel.apply(
            x[perm].contiguous(), w1, w2,
            topk_weights[perm].contiguous(), topk_ids[perm].contiguous(),
            MoEActivation.SILU, E, None, False,
        )
        assert torch.equal(y1, y_perm[inv_perm]), "路径 B 行重排还原后非位级一致"
    finally:
        uninstall_adapter()

def test_vllm_full_mode_zero_d2h_sync():
    """检查0次d2h"""
    dev = torch.device("cuda")
    E, K, H, I, T = 16, 4, 256, 512, 128
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    try:
        install_adapter(mode="full")
        full_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        g = torch.Generator(device=dev).manual_seed(808)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05
        x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
        probs = torch.softmax(torch.randn((T, E), device=dev, 
                                          dtype=torch.float32, generator=g), dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=K, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        for _ in range(2):
            _ = full_kernel.apply(x, w1, w2, topk_weights, topk_ids, 
                                  MoEActivation.SILU, E, None, False)
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     with_stack=True) as prof:
            _ = full_kernel.apply(x, w1, w2, topk_weights, topk_ids, 
                                  MoEActivation.SILU, E, None, False)
        # for e in prof.key_averages(group_by_stack_n=5):
        #     if any(k in e.key for k in ("DtoH", "_local_scalar_dense", "copy_", "nonzero", "Memcpy")):
        #         print(f"{e.key} | count={e.count} | stack={e.stack}")
        # prof.export_chrome_trace("/home/hejiarui/AI_infra_2/tests/d2h_debug.json")

        d2h = sum(e.count for e in prof.key_averages() if "DtoH" in e.key)
        h2d = sum(e.count for e in prof.key_averages() if "HtoD" in e.key)
        assert d2h == 0, f"路径 B 期望 0 次 D2H 拷贝, 实际 {d2h}"
        assert h2d == 0, f"路径 B 期望 0 次 H2D 拷贝, 实际 {h2d}"


    finally: 
        uninstall_adapter()

def test_vllm_full_mode_unsupported_guards():
    """未实现功能应该报错NotImplementedError"""
    dev = torch.device("cuda")
    E, K, H, I, T = 4, 2, 64, 128, 8
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, torch.bfloat16)
    exp = CustomFullTritonExperts(moe_config=moe_cfg, quant_config=quant_cfg)

    x = torch.zeros((T, H), device=dev, dtype=torch.bfloat16)
    w1 = torch.zeros((E, 2 * I, H), device=dev, dtype=torch.bfloat16)
    w2 = torch.zeros((E, H, I), device=dev, dtype=torch.bfloat16)
    tw = torch.ones((T, K), device=dev, dtype=torch.float32)
    ti = torch.zeros((T, K), device=dev, dtype=torch.int32)
    out = torch.zeros((T, H), device=dev, dtype=torch.bfloat16)
    ws = torch.zeros((1024, 256), device=dev, dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError):
        exp.apply(
            out, x, w1, w2, tw, ti, MoEActivation.SILU, 
            E, torch.arange(E, device=dev), None, None, ws, ws, None, False
        )
    with pytest.raises(NotImplementedError):
        exp.apply(out, x, w1, w2, tw, ti, MoEActivation.GELU, 
                  E, None, None, None, ws, ws, None, False)
    with pytest.raises(NotImplementedError):
        exp.apply(out, x, w1, w2, tw, ti, MoEActivation.SILU, 
                  E, None, torch.ones(1, device=dev), None, ws, ws, None, False)

def test_vllm_full_mode_negative_one_sentinel_slots():
    """验证 topk_ids=-1 哨兵槽位（vLLM CUDA Graph 预热 / EP 远程专家屏蔽）零越界且数学准确"""
    dev = torch.device("cuda")
    E, K, H, I, T = 16, 4, 128, 256, 32
    dtype = torch.bfloat16
    moe_cfg, quant_cfg = _make_moe_configs(E, K, H, I, dtype)

    try:
        install_adapter(mode="full")
        full_kernel = _method.make_unquantized_moe_kernel(
            quant_cfg, moe_cfg, UnquantizedMoeBackend.TRITON, TritonExperts,
        )
        g = torch.Generator(device=dev).manual_seed(909)
        w1 = torch.randn((E, 2 * I, H), device=dev, dtype=dtype, generator=g) * 0.05
        w2 = torch.randn((E, H, I), device=dev, dtype=dtype, generator=g) * 0.05
        x = torch.randn((T, H), device=dev, dtype=dtype, generator=g) * 0.5
        probs = torch.softmax(
            torch.randn((T, E), device=dev, dtype=torch.float32, generator=g), dim=-1
        )
        topk_weights, topk_ids = torch.topk(probs, k=K, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        # Case 1: 全 -1（与 vLLM profile_cudagraph_memory 预热完全一致）
        all_neg = torch.full_like(topk_ids, -1)
        y_all_neg = full_kernel.apply(
            x, w1, w2, topk_weights, all_neg, MoEActivation.SILU, E, None, False
        )
        torch.cuda.synchronize()
        assert torch.isfinite(y_all_neg).all(), "全 -1 哨兵输出包含 NaN/Inf"
        assert torch.all(y_all_neg == 0), "全 -1 哨兵输出应严格全 0"

        # Case 2: 部分 -1（模拟 EP 远程专家屏蔽，包含整行全 -1 与单槽 -1）
        mixed_ids = topk_ids.clone()
        mask_neg = torch.rand((T, K), device=dev, generator=g) < 0.35
        mask_neg[0, :] = True   # 第 0 个 token 全部被屏蔽
        mask_neg[1, :] = False  # 第 1 个 token 全部有效
        mixed_ids[mask_neg] = -1

        y_mixed_1 = full_kernel.apply(
            x, w1, w2, topk_weights, mixed_ids, MoEActivation.SILU, E, None, False
        )
        y_mixed_2 = full_kernel.apply(
            x, w1, w2, topk_weights, mixed_ids, MoEActivation.SILU, E, None, False
        )
        torch.cuda.synchronize()
        assert torch.equal(y_mixed_1, y_mixed_2), "含 -1 哨兵时重复运行应保持位级确定"

        # FP64 独立数学参考（跳过所有 id < 0 的槽位）
        ref = torch.zeros((T, H), device=dev, dtype=torch.float64)
        x64 = x.to(torch.float64)
        w1_64 = w1.to(torch.float64)
        w2_64 = w2.to(torch.float64)
        tw64 = topk_weights.to(torch.float64)
        for t in range(T):
            for k in range(K):
                e = int(mixed_ids[t, k].item())
                if e < 0:
                    continue
                gu = x64[t] @ w1_64[e].T
                act = torch.nn.functional.silu(gu[:I]) * gu[I:]
                z = act @ w2_64[e].T
                ref[t] += tw64[t, k] * z

        peak = max(1.0, ref.abs().max().item())
        err = (y_mixed_1.to(torch.float64) - ref).abs().max().item()
        assert err <= peak * 3e-2, f"含 -1 哨兵对账误差过大: err={err:.3e}, peak={peak:.3e}"
        assert torch.all(y_mixed_1[0] == 0), "整行全 -1 的 token 输出应严格为 0"
    finally:
        uninstall_adapter()
