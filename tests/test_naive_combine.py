from reference.naive_combine import naive_combine

def test_naive_combine(case):
    y = naive_combine(case["routing_weights"], case["expert_outputs"])
    assert y == case["expected_y"]