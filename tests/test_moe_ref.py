import pytest
import torch

from reference.layout_combine import layout_combine
from reference.moe_ref import MoEReference
from reference.torch_combine import torch_combine
from tests.fixture_utils import load_fixture


def make_model(
    num_experts: int = 3,
    hidden_size: int = 8,
    intermediate_size: int = 16,
    top_k: int = 2,
    norm_topk_prob: bool = False,
) -> MoEReference:
    torch.manual_seed(0)
    return MoEReference(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        dtype=torch.float64,
    )


def test_gate_outputs_num_experts():
    model = make_model(num_experts=3, top_k=2)
    assert model.gate.out_features == 3


def test_forward_fixed_matches_layout_combine():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64)
    expert_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 1], [0, 1]],
        dtype=torch.long,
    )
    routing_weights = torch.tensor(
        [[0.5, 0.25], [0.25, 0.5], [0.5, 0.125], [0.25, 0.25]],
        dtype=torch.float64,
    )

    y, z = model.forward_fixed(x, expert_ids, routing_weights)

    expected, _ = layout_combine(
        expert_ids.tolist(),
        routing_weights.tolist(),
        z.tolist(),
        model.num_experts,
    )

    assert y.tolist() == expected
    assert torch.equal(y, torch_combine(routing_weights, z))


def test_forward_fixed_matches_naive_shape():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64)
    expert_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 1], [0, 1]],
        dtype=torch.long,
    )
    routing_weights = torch.rand(4, 2, dtype=torch.float64)

    y, z = model.forward_fixed(x, expert_ids, routing_weights)

    assert z.shape == (4, 2, 8)
    assert y.shape == (4, 8)
    assert y.dtype == torch.float64


def test_forward_router_shape_and_weights():
    model = make_model(num_experts=3, top_k=2)
    x = torch.randn(4, 8, dtype=torch.float64)

    y, z, ids, weights, logits = model.forward_router(x)

    assert logits.shape == (4, 3)
    assert ids.shape == (4, 2)
    assert weights.shape == (4, 2)
    assert z.shape == (4, 2, 8)
    assert y.shape == (4, 8)

    assert torch.all(ids >= 0)
    assert torch.all(ids < 3)
    assert torch.all(weights >= 0)
    assert torch.all(weights <= 1)

    # norm_topk_prob=False: 权重和通常小于 1
    assert torch.all(weights.sum(dim=-1) <= 1.0 + 1e-12)

    assert torch.equal(y, torch_combine(weights, z))


def test_forward_router_matches_manual_math():
    model = make_model(num_experts=3, top_k=2)
    x = torch.randn(4, 8, dtype=torch.float64)

    logits = model.gate(x)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float64)
    weights, ids = torch.topk(probs, 2, dim=-1)
    weights = weights.to(x.dtype)
    z = model.experts(x, ids)
    y_manual = torch_combine(weights, z)

    y, z_ref, ids_ref, weights_ref, logits_ref = model.forward_router(x)

    assert torch.equal(logits_ref, logits)
    assert torch.equal(ids_ref, ids)
    assert torch.equal(weights_ref, weights)
    assert torch.equal(z_ref, z)
    assert torch.equal(y, y_manual)


def test_forward_router_renormalize():
    model = make_model(num_experts=3, top_k=2, norm_topk_prob=True)
    x = torch.randn(4, 8, dtype=torch.float64)

    _, _, _, weights, _ = model.forward_router(x)

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(4, dtype=torch.float64),
        atol=1e-12,
    )


def test_forward_router_backward():
    model = make_model(num_experts=3, top_k=2)
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)

    y, _, ids, _, _ = model.forward_router(x)
    y.sum().backward()

    assert x.grad is not None
    assert model.gate.weight.grad is not None
    for expert_id in set(ids.flatten().tolist()):
        assert model.experts.experts[expert_id].up.weight.grad is not None


def test_forward_router_empty_tokens():
    model = make_model(num_experts=3, top_k=2)
    x = torch.empty(0, 8, dtype=torch.float64)

    y, z, ids, weights, logits = model.forward_router(x)

    assert y.shape == (0, 8)
    assert z.shape == (0, 2, 8)
    assert ids.shape == (0, 2)
    assert weights.shape == (0, 2)
    assert logits.shape == (0, 3)


def test_top_k_validation():
    with pytest.raises(ValueError):
        MoEReference(
            num_experts=3,
            hidden_size=8,
            intermediate_size=16,
            top_k=4,
            dtype=torch.float64,
        )


def test_torch_combine_on_hand_fixture():
    data = load_fixture("hand_case_4t3e2")
    weights = torch.tensor(data["routing_weights"], dtype=torch.float64)
    z = torch.tensor(data["expert_outputs"], dtype=torch.float64)
    expected = torch.tensor(data["expected_y"], dtype=torch.float64)

    assert torch.equal(torch_combine(weights, z), expected)
