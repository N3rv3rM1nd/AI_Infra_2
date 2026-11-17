def test_fixture_metadata(case):
    """
    case fixture 会调用 conftest.validate_case;
    这里再显式断言关键元数据。
    """
    T, E, K = case["T"], case["E"], case["K"]

    assert len(case["counts"]) == E
    assert sum(case["counts"]) == T * K
    assert case["offsets"][0] == 0
    assert case["offsets"][-1] == T * K

    assert len(case["perm"]) == T * K
    assert len(case["inv"]) == T
    assert all(len(row) == K for row in case["inv"])

    assert len(case["permuted_expert_ids"]) == T * K
    assert len(case["permuted_expert_outputs"]) == T * K
