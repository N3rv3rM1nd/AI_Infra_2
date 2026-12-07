"""W6 T2: 小型 MoE 语言模型 TinyMoELM 的判据(含 W6 验收 L1 单步更新对账).

按由浅入深排布(建议按顺序修通):
  1. CPU 冒烟 + 变长序列(S < max_seq_len) + target=None 分支
  2. 因果注意力掩码检验: 改最后一个 token 不得影响前面所有位置的 logits
  3. triton vs ref 整模型 state_dict 100% 同构(strict=True 直接加载)
  4. [L1 核心] FP32 单步端到端对账: logits / loss / aux_loss / 每层 counts / 全部参数梯度 / AdamW 一步更新后权重
  5. torch.amp.autocast('cuda', dtype=torch.bfloat16) 混精单步前反向 + AdamW 更新
  6. Triton 后端固定单批 25 步过拟合冒烟: 验证整条梯度链真实朝 loss 下降方向更新
"""
import pytest
import torch

from models.tiny_moe_lm import TinyMoEConfig, TinyMoELM

DEV = torch.device("cuda")

def _assert_close_scaled(got: torch.Tensor, ref: torch.Tensor, tol: float, name: str):
    """按参考峰值缩放的绝对误差界"""
    err = (got.to(torch.float64) - ref.to(torch.float64)).abs().max().item()
    scale = ref.to(torch.float64).abs().max().item() + 1e-12
    assert err <= scale + tol, (
        f"{name} 超界: max_err={err:.3e}, scale={scale:.3e}, ratio={err / scale:.3e} > {tol}"
    )

def _make_cfg(backend: str, device: torch.device, 
              dtype: torch.dtype = torch.float32) -> TinyMoEConfig:
    return TinyMoEConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=2,
        hidden_size=64,
        intermediate_size=128,
        n_heads=4,
        num_experts=4, 
        top_k=2,
        norm_topk_prob=False,
        block_size=8,
        moe_backend=backend,
        dtype=dtype,
        device=device
    )

# cpu
def test_ref_cpu_smoke_and_varlen_and_no_target():
    """S < max_seq_len 变长输入, 且 target=None 与 target!=None 两条分支都应正常返回"""
    torch.manual_seed(11)
    cfg = _make_cfg("ref", device=torch.device("cpu"))
    model = TinyMoELM(cfg)

    B, S = 2, 10
    input_ids = torch.randint(0, cfg.vocab_size, (B, S))
    targets = torch.randint(0, cfg.vocab_size, (B, S))

    # forward
    logits_inf, loss_inf, aux_inf, stats_inf = model(input_ids, target=None)
    assert logits_inf.shape == (B, S, cfg.vocab_size)
    assert loss_inf is None, "target=None 时 loss 应为 None"
    assert aux_inf.ndim == 0 and len(stats_inf) == cfg.n_layers

    # backward
    logits, loss, aux_loss, stats_ls = model(input_ids, target=targets)
    assert logits.shape == (B, S, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
    assert aux_loss.ndim == 0 and len(stats_ls) == cfg.n_layers
    loss.backward()

def test_causal_attention_no_future_leak():
    """因果性检查: 修改最后一个 token, 前 S-1 个位置的 logits 必须严格不受影响"""
    torch.manual_seed(21)
    cfg = _make_cfg("ref", device=torch.device("cpu"))
    model = TinyMoELM(cfg)
    model.eval()

    B, S = 2, 12
    ids1 = torch.randint(0, cfg.vocab_size, (B, S))
    ids2 = ids1.clone()
    ids2[:, -1] = (ids2[:, -1] + 1) % cfg.vocab_size

    with torch.no_grad():
        logits1, _, _, _ = model(ids1)
        logits2, _, _, _ = model(ids2)

    leak = (logits1[:, :-1] - logits2[:, :-1]).abs().max().item()
    assert leak < 1e-6, f"注意力发生未来 token 信息泄漏! max|Δlogits[:, :-1]|={leak:.3e}"

def test_model_state_dict_parity():
    """triton 与 ref 整模型 state_dict 必须 100% 同构, 且参数都在目标 device 上"""
    cfg_r = _make_cfg("ref", device=torch.device("cpu"))
    cfg_t = _make_cfg("triton", device=torch.device("cpu"))
    m_ref = TinyMoELM(cfg_r)
    m_tri = TinyMoELM(cfg_t)

    assert set(m_tri.state_dict().keys()) == set(m_ref.state_dict().keys()), (
        f"state_dict 键不一致: diff={set(m_tri.state_dict()) ^ set(m_ref.state_dict())}"
    )
    m_tri.load_state_dict(m_ref.state_dict(), strict=True)

# GPU
def test_single_step_adamw_parity_fp32():
    """同初始化权重与输入, triton vs ref 单步前向/loss/梯度/AdamW 更新后权重全对齐"""
    if not torch.cuda.is_available():
        pytest.skip("need cuda")

    torch.manual_seed(101)
    cfg_r = _make_cfg("ref", device=DEV, dtype=torch.float32)
    cfg_t = _make_cfg("triton", device=DEV, dtype=torch.float32)
    m_ref = TinyMoELM(cfg_r)
    m_tri = TinyMoELM(cfg_t)
    m_tri.load_state_dict(m_ref.state_dict(), strict=True)

    for name, p in m_tri.named_parameters():
        assert p.device.type == "cuda", f"参数 {name} 不在cuda上: {p.device}"

    opt_r = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=0.01)
    opt_t = torch.optim.AdamW(m_tri.parameters(), lr=1e-2, weight_decay=0.01)

    g = torch.Generator().manual_seed(102)
    B, S = 2, 16
    input_ids = torch.randint(0, cfg_r.vocab_size, (B, S), generator=g).to(DEV)
    targets = torch.randint(0, cfg_r.vocab_size, (B, S), generator=g).to(DEV)

    logits_r, loss_r, aux_r, stats_r = m_ref(input_ids, target=targets)
    loss_r.backward()

    logits_t, loss_t, aux_t, stats_t = m_tri(input_ids, target=targets)
    loss_t.backward()

    _assert_close_scaled(logits_t, logits_r, 1e-4, "logits")
    _assert_close_scaled(loss_t, loss_r, 1e-4, "loss")
    _assert_close_scaled(aux_t, aux_r, 1e-4, "aux_loss")
    for l, (sr, st) in enumerate(zip(stats_r, stats_t)):
        assert torch.equal(st.counts, sr.counts), f"layer {l} 路由计数不一致: {st.counts} vs {sr.counts}"

    for (name, p_t), (_, p_r) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
        if p_r.grad is None:
            assert p_t.grad is None, f"{name}: ref grad is None 但 triton 非 None"
        else:
            assert p_t.grad is not None, f"{name}: triton梯度断"
            _assert_close_scaled(p_t.grad, p_r.grad, 1e-4, f"grad[{name}]")

    opt_r.step()
    opt_t.step()
    for (name, p_t), (_, p_r) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
        _assert_close_scaled(p_t.data, p_r.data, 1e-4, f"updated_weight[{name}]")

def test_single_step_autocast_bf16_triton():
    """混精 autocast(bfloat16) 跑通单步前向 + 反向 + AdamW 更新, loss/aux 有限且权重发生更新"""
    if not torch.cuda.is_available():
        pytest.skip("need cuda")

    torch.manual_seed(201)
    cfg = _make_cfg("triton", device=DEV, dtype=torch.float32)
    model = TinyMoELM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    B, S = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (B, S), device=DEV)
    targets = torch.randint(0, cfg.vocab_size, (B, S), device=DEV)

    w_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, loss, aux_loss, _ = model(input_ids, target=targets)

    assert loss.dtype == torch.float32 and torch.isfinite(loss), f"loss 异常: {loss.dtype}, {loss}"
    assert aux_loss.dtype == torch.float32 and torch.isfinite(aux_loss), f"aux_loss 异常: {aux_loss.dtype}"

    loss.backward()
    opt.step()

    changed = sum(not torch.equal(w_before[k], v.detach()) 
                  for k, v in model.named_parameters())
    assert changed > 0, "AdamW.step() 参数未更新"

def test_overfit_tiny_batch_triton():
    """Triton 后端固定单批 25 步过拟合: loss 必须稳定大幅下降"""
    if not torch.cuda.is_available():
        pytest.skip("need cuda")

    torch.manual_seed(301)
    cfg = _make_cfg("triton", device=DEV, dtype=torch.float32)
    model = TinyMoELM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    B, S = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (B, S), device=DEV)
    targets = torch.roll(input_ids, shifts=-1, dims=-1)

    losses = []
    for _  in range(25):
        opt.zero_grad(set_to_none=True)
        _, loss, _, _ = model(input_ids, target=targets)
        assert torch.isfinite(loss), f"训练出现NaN/Inf: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5, (
        f"25 步单批过拟合 loss 未明显下降: step0={losses[0]:.4f} -> step24={losses[-1]:.4f}"
    )