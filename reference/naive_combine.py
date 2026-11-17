from collections.abc import Sequence

def naive_combine(
    routing_weights: Sequence[Sequence[float]],
    expert_outputs: Sequence[Sequence[Sequence[float]]]
) -> list[list[float]]:
    """
    combine-only oracle，z 已经由专家计算好，不使用 expert_ids。

    routing_weights: [T][K]
    expert_outputs: [T][K][H]
    return: [T][H]

    精度：Python float（float64 语义），不是 FP32。
    """
    n_token = len(routing_weights)
    if n_token == 0:
        return []

    topk = len(routing_weights[0])
    n_hidden = len(expert_outputs[0][0])

    y = [[0.0] * n_hidden for _ in range(n_token)]
    for t in range(n_token):
        for j in range(topk):
            a = routing_weights[t][j]
            z = expert_outputs[t][j]
            for h in range(n_hidden):
                y[t][h] += a * z[h]

    return y