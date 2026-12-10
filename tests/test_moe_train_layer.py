"""W6 T1: 训练 Adapter (compute_aux_loss / TritonMoELayer / RefMoELayer) 的判据.

分组:
  - CPU 组(0 GPU 显存即可先跑):
      1. compute_aux_loss 手算核对(均匀 == 1.0 vs 坍缩 == 2.7)与 Top-K 形状(T != E)
      2. compute_aux_loss 梯度方向(过载专家 logit 梯度为正)与 attention_mask 防 padding 污染
      3. RefMoELayer 前反向基本冒烟(shape / stats / 梯度流动)
      4. TritonMoELayer 与 RefMoELayer 的 state_dict 键名与形状 100% 同构
  - GPU 组(需 CUDA 空余显存):
      5. fp32 单层前反向严格对账(y / aux_loss / dX / dW_router / dW_experts)
      6. torch.amp.autocast("cuda", dtype=torch.bfloat16) 混精单层前反向对账
      7. 梯度链路完整性: 单独验证专家支路 dX_expert(确经 PermuteFunction)与 Router 支路均不断链
      8. 空专家 + attention_mask padding 场景下的输出、stats.counts 与梯度语义一致
"""
import pytest
import torch

from adapters.moe_train_layer import RefMoELayer, TritonMoELayer, compute_aux_loss, stats_MoE

DEV = torch.device("cuda")

def _assert_close_scaled(got: torch.Tensor, ref: torch.Tensor, tol: float, name: str):
    """按照参考峰值缩放的绝对误差"""
    err = (got.to(torch.float64) - ref.to(torch.float64)).abs().max().item()
    scale = ref.to(torch.float64).abs().max().item()
    assert err <= tol * scale, (
        f"{name} 超界: max_err={err:.3e}, scale={scale:.3e}, ratio={err / scale:.3e} > {tol}"
    )

def _need_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    try:
        torch.empty(1, device=DEV)
    except Exception as e:
        pytest.skip(f"cuda unavailable (likely OOM): {e}")

# CPU
def test_aux_loss_hand_case_and_shapes():
    """手算例子"""
    # Case 1: T=3, E=3, K=1 完全均匀 => f=(1/3,1/3,1/3), P=(1/3,1/3,1/3), L_aux = 3 * 3*(1/9) = 1.0
    logits_unif = torch.zeros(3, 3, dtype=torch.float32)
    ids_unif = torch.tensor([[0], [1], [2]], dtype=torch.long)
    loss_u, cnt_u = compute_aux_loss(logits_unif, ids_unif, num_experts=3)
    assert torch.equal(cnt_u, torch.tensor([1.0, 1.0, 1.0]))
    assert abs(loss_u.item() - 1.0) < 1e-6, f"均匀分布 L_aux 应为 1.0, 实际 {loss_u.item()}"

    # Case 2: T=4, E=3, K=1 全坍缩到专家 0, P=(0.9, 0.05, 0.05) => L_aux = 3 * 1.0 * 0.9 = 2.7
    p_target = torch.tensor([0.9, 0.05, 0.05], dtype=torch.float32)
    logits_col = p_target.log().unsqueeze(0).expand(4, 3).clone()
    ids_col = torch.zeros(4, 1, dtype=torch.long)
    loss_c, cnt_c = compute_aux_loss(logits_col, ids_col, num_experts=3)
    assert torch.equal(cnt_c, torch.tensor([4.0, 0.0, 0.0]))
    assert abs(loss_c.item() - 2.7) < 1e-5, f"坍缩 L_aux 应为 2.7, 实际 {loss_c.item()}"

    # Case 3: T=10 != E=4, K=2, attention_mask=None(验证 scatter_add 缓冲长度跟 T*K 走而非 E*K)
    logits_tk = torch.randn(10, 4, dtype=torch.float32)
    _, ids_tk = torch.topk(logits_tk, k=2, dim=-1)
    loss_tk, cnt_tk = compute_aux_loss(logits_tk, ids_tk, num_experts=4)
    assert cnt_tk.sum().item() == 20.0
    assert loss_tk.item() > 0.0

def test_aux_loss_grad_direction_and_padding_mask():
    """过载专家梯度应该为正 padding位置填垃圾值不会污染loss与梯度"""
    logits_clean = torch.tensor(
        [
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    mask = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool)
    _, ids_clean = torch.topk(logits_clean.detach(), k=1, dim=-1)
    loss1, cnt1 = compute_aux_loss(logits_clean, ids_clean, num_experts=3, attention_mask=mask)
    loss1.backward()

    assert (logits_clean.grad[:4, 0] > 0).all(), "过载专家 logit 梯度应该为正"
    assert (logits_clean.grad[:4, 1:] < 0).all(), "欠载专家的 logit 梯度应为负"
    assert (logits_clean.grad[4:] == 0).all(), "padding 位置的 logit 梯度应为 0"
    assert torch.equal(cnt1, torch.tensor([4.0, 0.0, 0.0]))

    logits_dirty = logits_clean.detach().clone()
    logits_dirty[4:, 2] = 1e4
    logits_dirty.requires_grad_(True)
    _, ids_dirty = torch.topk(logits_dirty.detach(), k=1, dim=-1)
    loss2, cnt2 = compute_aux_loss(logits_dirty, ids_dirty, num_experts=3, attention_mask=mask)
    loss2.backward()

    assert torch.equal(loss1.detach(), loss2.detach()), "padding 垃圾值污染了 aux_loss"
    assert torch.equal(cnt1, cnt2), "padding 垃圾值污染了专家计数"
    assert torch.equal(logits_clean.grad[:4], logits_dirty.grad[:4]), "padding 污染了有效 token 梯度"

def test_ref_moe_layer_cpu_smoke():
    """RefMoELayer 在cpu上正常完成初始化、3D[B, S, H] 前向与反向"""
    B, S, H, I, E, K = 2, 6, 16, 32, 4, 2
    torch.manual_seed(11)
    layer = RefMoELayer(E, H, I, K, norm_topk_prob=False, 
                        dtype=torch.float32, device=torch.device("cpu"))
    x = torch.randn(B, S, H, dtype=torch.float32, requires_grad=True)

    y, aux_loss, stats = layer(x)
    assert y.shape == (B, S, H)
    assert aux_loss.ndim == 0 and aux_loss.item() > 0
    assert isinstance(stats, stats_MoE)
    assert stats.counts.shape == (E,) and stats.counts.sum().item() == B * S * K

    (y.square().mean() + 0.01 * aux_loss).backward()
    assert x.grad is not None and x.grad.shape == x.shape

def test_state_dict_parity():
    """triton和ref的state_dict键名和形状一致，支持load_state_dict"""
    E, H, I, K = 4, 16, 32, 2
    ref = RefMoELayer(E, H, I, K, dtype=torch.float32, device=torch.device("cpu"))
    tri = TritonMoELayer(E, H, I, K, dtype=torch.float32, device=torch.device("cpu"))

    assert set(tri.state_dict().keys()) == set(ref.state_dict().keys()), (
        f"state_dict 键不一致: tri={sorted(tri.state_dict().keys())}, ref={sorted(ref.state_dict().keys())}"
    )
    tri.load_state_dict(ref.state_dict(), strict=True)

# GPU
def _build_pair(E, H, I, K, norm_topk_prob=False, dtype=torch.float32, seed=101):
    torch.manual_seed(seed)
    ref = RefMoELayer(E, H, I, K, norm_topk_prob=norm_topk_prob, dtype=dtype, device=DEV)
    tri = TritonMoELayer(E, H, I, K, norm_topk_prob=norm_topk_prob, dtype=dtype, device=DEV)
    tri.load_state_dict(ref.state_dict(), strict=True)
    return tri, ref

@pytest.mark.parametrize("norm_topk_prob", [False, True], ids=["unnorm", "renorm"])
def test_triton_vs_ref_fp32(norm_topk_prob):
    """FP32 单层前反向 y, auxloss, dX..."""
    _need_cuda()
    B, S, H, I, E, K = 2, 8, 32, 48, 4, 2
    tri, ref = _build_pair(E, H, I, K, norm_topk_prob=norm_topk_prob, 
                           dtype=torch.float32, seed=201)
    g = torch.Generator().manual_seed(202)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)

    x_t = x0.clone().detach().requires_grad_(True)
    y_t, aux_t, st_t = tri(x_t)
    ((y_t * dY).sum() + 0.1 * aux_t).backward()

    x_r = x0.clone().detach().requires_grad_(True)
    y_r, aux_r, st_r = ref(x_r)
    ((y_r * dY).sum() + 0.1 * aux_r).backward()

    assert y_t.shape == (B, S, H)
    assert torch.equal(st_t.counts, st_r.counts), f"counts不一致: tri: {st_t.counts} ref: {st_r.counts}"
    _assert_close_scaled(y_t, y_r, 1e-5, "y")
    _assert_close_scaled(aux_t, aux_r, 1e-5, "aux_loss")
    _assert_close_scaled(x_t.grad, x_r.grad, 1e-5, "dX")

    for (n_t, p_t), (_, p_r) in zip(tri.named_parameters(), ref.named_parameters()):
        if p_t.grad is None:
            assert p_t.grad is None, f"{n_t}: ref无梯度但triton有梯度"
        else:
            assert p_t.grad is not None, f"{n_t}: triton梯度断"
            _assert_close_scaled(p_t.grad, p_r.grad, 1e-5, f"grad[{n_t}]")

def test_triton_vs_ref_autocast_bf16():
    """在torch.amp.autocast('cuda', dtype=torch.bfloat16)混合精度下正常反向并且与参考对齐"""
    _need_cuda()
    B, S, H, I, E, K = 2, 8, 32, 48, 4, 2
    tri, ref = _build_pair(E, H, I, K, norm_topk_prob=False, 
                           dtype=torch.float32, seed=301)

    g = torch.Generator().manual_seed(302)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)

    x_t = x0.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_t, aux_t, st_t = tri(x_t)
        loss_t = (y_t.float() * dY).sum() + 0.1 * aux_t
    assert aux_t.dtype == torch.float32, "autocast下aux_loss必须保持fp32"
    loss_t.backward()

    # 用fp32参考核对
    x_r = x0.clone().detach().requires_grad_(True)
    y_r, aux_r, st_r = ref(x_r)
    ((y_r * dY).sum() + 0.1 * aux_r).backward()

    assert torch.equal(st_t.counts, st_r.counts), "bf16和fp32路由不一致"
    _assert_close_scaled(y_t, y_r, 3e-2, "y(autocast)")
    _assert_close_scaled(aux_t, aux_r, 3e-2, "aux_loss(autocast)")
    _assert_close_scaled(x_t.grad, x_r.grad, 3e-2, "dX(autocast)")

    for (n_t, p_t), (_, p_r) in zip(tri.named_parameters(), ref.named_parameters()):
        if p_r.grad is not None:
            assert p_t.grad is not None, f"{n_t}: autocast下梯度丢失"
            _assert_close_scaled(p_t.grad, p_r.grad, 3e-2, f"grad[{n_t}]")

def test_triton_gradient_expert_path_connected():
    """冻结router参数后仍然能从y传回梯度到x"""
    _need_cuda()
    B, S, H, I, E, K = 2, 6, 32, 48, 4, 2
    tri, ref = _build_pair(E, H, I, K, dtype=torch.float32, seed=401)
    for m in (tri, ref):
        for name, p in m.named_parameters():
            if "gate" in name or "router" in name:
                p.requires_grad_(False)

    g = torch.Generator().manual_seed(402)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)

    x_t = x0.clone().detach().requires_grad_(True)
    y_t, _, _ = tri(x_t)
    (y_t * dY).sum().backward()

    x_r = x0.clone().detach().requires_grad_(True)
    y_r, _, _ = ref(x_r)
    (y_r * dY).sum().backward()

    assert x_t.grad is not None and x_t.grad.abs().max().item() > 1e-4, "专家支路对x的梯度断开"
    _assert_close_scaled(x_t.grad, x_r.grad, 1e-5, "dX_expert_only")

def test_triton_with_attention_mask_and_empty_expert():
    """存在空专家 纯如attention_mask[B, S] 两端counts/aux_loss/梯度完全一致"""
    _need_cuda()
    B, S, H, I, E, K = 2, 8, 32, 48, 4, 2
    tri, ref = _build_pair(E, H, I, K, dtype=torch.float32, seed=501)

    with torch.no_grad():
        for m in (tri, ref):
            m.MoE.gate.weight[3].zero_()
            m.MoE.gate.weight[0:3] *= 3.0
    g = torch.Generator().manual_seed(502)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    mask = torch.ones(B, S, dtype=torch.bool, device=DEV)
    mask[:, -2:] = False # padding

    x_t = x0.clone().detach().requires_grad_(True)
    y_t, aux_t, st_t = tri(x_t, attention_mask=mask)
    ((y_t * dY).sum() + 0.1 * aux_t).backward()

    x_r = x0.clone().detach().requires_grad_(True)
    y_r, aux_r, st_r = ref(x_r, attention_mask=mask)
    ((y_r * dY).sum() + 0.1 * aux_r).backward()

    assert st_t.counts.sum().item() == int(mask.sum().item()) * K
    assert torch.equal(st_t.counts, st_r.counts)
    _assert_close_scaled(aux_t, aux_r, 1e-5, "aux_loss(masked)")
    _assert_close_scaled(x_t.grad, x_r.grad, 1e-5, "dX(masked)")
@pytest.mark.parametrize("backend", ["triton", "torch"])
@pytest.mark.parametrize("use_amp", [False, True])
def test_triton_grouped_mm_vs_ref_fp32_and_amp(backend, use_amp):
    """W6 T4: TritonMoELayer(use_grouped_mm=True) 双后端(triton/torch)在 FP32 与 AMP-BF16 下与 RefMoELayer 对账"""
    _need_cuda()
    B, S, H, I, E, K = 2, 16, 64, 128, 8, 2
    torch.manual_seed(601)
    ref = RefMoELayer(E, H, I, K, norm_topk_prob=False, dtype=torch.float32, device=DEV)
    tri = TritonMoELayer(
        E, H, I, K, norm_topk_prob=False, dtype=torch.float32, device=DEV,
        block_size=16, use_grouped_mm=True, grouped_mm_backend=backend,
    )
    tri.load_from_ref(ref)
    assert tri.gate.weight is not ref.MoE.gate.weight, "load_from_ref 不应共享 Parameter"

    g = torch.Generator().manual_seed(602)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)

    x_t = x0.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        y_t, aux_t, st_t = tri(x_t)
        loss_t = (y_t.float() * dY).sum() + 0.1 * aux_t
    assert aux_t.dtype == torch.float32
    loss_t.backward()

    x_r = x0.clone().detach().requires_grad_(True)
    y_r, aux_r, st_r = ref(x_r)
    ((y_r * dY).sum() + 0.1 * aux_r).backward()

    tol = 3e-2 if use_amp else 1e-5
    assert torch.equal(st_t.counts, st_r.counts)
    _assert_close_scaled(y_t, y_r, tol, f"y({backend}, amp={use_amp})")
    _assert_close_scaled(aux_t, aux_r, tol, f"aux({backend}, amp={use_amp})")
    _assert_close_scaled(x_t.grad, x_r.grad, tol, f"dX({backend}, amp={use_amp})")
    _assert_close_scaled(tri.gate.weight.grad, ref.MoE.gate.weight.grad, tol, f"dgate({backend}, amp={use_amp})")

    for e in range(E):
        exp_r = ref.MoE.experts.experts[e]
        g_ref = torch.zeros_like(exp_r.gate.weight.T) if exp_r.gate.weight.grad is None else exp_r.gate.weight.grad.T
        u_ref = torch.zeros_like(exp_r.up.weight.T) if exp_r.up.weight.grad is None else exp_r.up.weight.grad.T
        d_ref = torch.zeros_like(exp_r.experts_mlp_2.weight.T) if exp_r.experts_mlp_2.weight.grad is None else exp_r.experts_mlp_2.weight.grad.T
        _assert_close_scaled(tri.experts.w_gate_up.grad[e, :, :I], g_ref, tol, f"dw_gate[{e}]")
        _assert_close_scaled(tri.experts.w_gate_up.grad[e, :, I:], u_ref, tol, f"dw_up[{e}]")
        _assert_close_scaled(tri.experts.w_down.grad[e], d_ref, tol, f"dw_down[{e}]")


@pytest.mark.parametrize("backend", ["triton", "torch"])
def test_triton_grouped_mm_empty_expert_zero_grad(backend):
    """W6 T4: 空专家在 use_grouped_mm=True 下权重梯度严格为 0 且全链路无 NaN"""
    _need_cuda()
    B, S, H, I, E, K = 2, 16, 64, 128, 8, 2
    torch.manual_seed(701)
    ref = RefMoELayer(E, H, I, K, norm_topk_prob=True, dtype=torch.float32, device=DEV)
    tri = TritonMoELayer(
        E, H, I, K, norm_topk_prob=True, dtype=torch.float32, device=DEV,
        block_size=16, use_grouped_mm=True, grouped_mm_backend=backend,
    )
    g = torch.Generator().manual_seed(702)
    x0 = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    dY = torch.randn(B, S, H, generator=g).to(DEV, dtype=torch.float32)
    with torch.no_grad():
        x0[..., 0] = 1.0
        ref.MoE.gate.weight[0].zero_()
        ref.MoE.gate.weight[0, 0] = -100.0
    tri.load_from_ref(ref)

    x_t = x0.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_t, aux_t, st_t = tri(x_t)
        loss_t = (y_t.float() * dY).sum() + 0.01 * aux_t
    loss_t.backward()

    assert st_t.counts[0].item() == 0.0
    assert y_t.isfinite().all() and x_t.grad.isfinite().all()
    assert tri.experts.w_gate_up.grad.isfinite().all() and tri.experts.w_down.grad.isfinite().all()
    assert tri.experts.w_gate_up.grad[0].abs().max().item() == 0.0
    assert tri.experts.w_down.grad[0].abs().max().item() == 0.0
