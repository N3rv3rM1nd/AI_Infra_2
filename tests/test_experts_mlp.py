import pytest
import torch

from reference.experts import ExpertsMLP


def make_model(
    num_experts: int = 3,
    hidden_size: int = 8,
    intermediate_size: int = 16,
) -> ExpertsMLP:
    torch.manual_seed(0)
    return ExpertsMLP(num_experts, hidden_size, intermediate_size).double()


def test_experts_mlp_shape():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64)
    expert_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 1], [0, 1]],
        dtype=torch.long,
    )

    z = model(x, expert_ids)

    assert z.shape == (4, 2, 8)
    assert z.dtype == torch.float64


def test_experts_mlp_matches_manual_indexing():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64)
    expert_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 1], [0, 1]],
        dtype=torch.long,
    )

    z = model(x, expert_ids)

    expected = torch.stack(
        [
            torch.stack(
                [
                    model.experts[int(expert_ids[t, k])](x[t])
                    for k in range(expert_ids.shape[1])
                ],
                dim=0,
            )
            for t in range(x.shape[0])
        ],
        dim=0,
    )

    assert torch.equal(z, expected)


def test_experts_mlp_empty_tokens():
    model = make_model()
    x = torch.empty(0, 8, dtype=torch.float64)
    expert_ids = torch.empty(0, 2, dtype=torch.long)

    z = model(x, expert_ids)

    assert z.shape == (0, 2, 8)
    assert z.dtype == torch.float64


def test_experts_mlp_empty_slots():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64)
    expert_ids = torch.empty(4, 0, dtype=torch.long)

    z = model(x, expert_ids)

    assert z.shape == (4, 0, 8)
    assert z.dtype == torch.float64


def test_experts_mlp_invalid_expert_id():
    model = make_model()
    x = torch.randn(2, 8, dtype=torch.float64)
    expert_ids = torch.tensor([[99, 0], [1, 2]], dtype=torch.long)

    with pytest.raises(IndexError):
        model(x, expert_ids)


def test_experts_mlp_backward():
    model = make_model()
    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    expert_ids = torch.tensor(
        [[0, 2], [1, 0], [2, 1], [0, 1]],
        dtype=torch.long,
    )

    z = model(x, expert_ids)
    z.sum().backward()

    assert x.grad is not None
    assert model.experts[0].up.weight.grad is not None
    assert model.experts[1].gate.weight.grad is not None
    assert model.experts[2].experts_mlp_2.weight.grad is not None
