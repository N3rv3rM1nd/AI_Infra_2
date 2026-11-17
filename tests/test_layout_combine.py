from reference.layout_combine import layout_combine
from reference.naive_combine import naive_combine


def _run(case):
    return layout_combine(
        case["expert_ids"],
        case["routing_weights"],
        case["expert_outputs"],
        case["E"],
    )


def test_layout_combine_matches_naive(case):
    y, _ = _run(case)
    expected = naive_combine(case["routing_weights"], case["expert_outputs"])
    assert y == expected
    assert y == case["expected_y"]


def test_layout_metadata_matches_fixture(case):
    _, layout = _run(case)

    assert layout["counts"] == case["counts"]
    assert layout["offsets"] == case["offsets"]
    assert [tuple(pair) for pair in layout["perm"]] == [
        tuple(pair) for pair in case["perm"]
    ]
    assert layout["inv"] == case["inv"]
    assert layout["permuted_expert_ids"] == case["permuted_expert_ids"]
    assert layout["permuted_token_idx"] == case["permuted_token_idx"]
    assert layout["permuted_slot_idx"] == case["permuted_slot_idx"]
    assert layout["permuted_weights"] == case["permuted_weights"]
    assert layout["permuted_expert_outputs"] == case["permuted_expert_outputs"]


def test_layout_perm_inv_identity(case):
    _, layout = _run(case)
    T, K = case["T"], case["K"]
    total = T * K

    assert len(layout["perm"]) == total
    assert len(layout["inv"]) == T

    for p, (t, k) in enumerate(layout["perm"]):
        assert 0 <= t < T
        assert 0 <= k < K
        assert layout["inv"][t][k] == p

    for t in range(T):
        for k in range(K):
            p = layout["inv"][t][k]
            assert layout["perm"][p] == (t, k)


def test_layout_counts_offsets_consistency(case):
    _, layout = _run(case)
    counts = layout["counts"]
    offsets = layout["offsets"]
    E = case["E"]
    total = case["T"] * case["K"]

    assert len(counts) == E
    assert len(offsets) == E + 1
    assert offsets[0] == 0
    assert offsets[-1] == total
    assert sum(counts) == total

    for e in range(E):
        assert counts[e] >= 0
        assert counts[e] == offsets[e + 1] - offsets[e]
        for p in range(offsets[e], offsets[e + 1]):
            assert layout["permuted_expert_ids"][p] == e


def test_layout_empty_expert(case):
    _, layout = _run(case)

    for e, count in enumerate(layout["counts"]):
        if count == 0:
            assert layout["offsets"][e] == layout["offsets"][e + 1]
            assert e not in layout["permuted_expert_ids"]


def test_layout_permuted_fields_match_perm(case):
    _, layout = _run(case)

    for p, (t, k) in enumerate(layout["perm"]):
        assert layout["permuted_expert_ids"][p] == case["expert_ids"][t][k]
        assert layout["permuted_token_idx"][p] == t
        assert layout["permuted_slot_idx"][p] == k
        assert layout["permuted_weights"][p] == case["routing_weights"][t][k]
        assert layout["permuted_expert_outputs"][p] == case["expert_outputs"][t][k]
