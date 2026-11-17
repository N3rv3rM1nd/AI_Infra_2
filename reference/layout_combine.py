from collections.abc import Sequence
from typing import Any

def layout_combine(
    expert_ids: Sequence[Sequence[float]], # [T][K]
    routing_weights: Sequence[Sequence[float]], # [T][k]
    expert_outputs: Sequence[Sequence[Sequence[float]]], # [T][K][H]
    num_experts: int, 
) -> tuple[Sequence[Any], dict[str, Any]]: # (y, layout)
    T = len(expert_ids); K = len(expert_ids[0]); H = len(expert_outputs[0][0])

    counts = [0] * num_experts
    offsets = [0] * (num_experts + 1)
    perm = [(0, 0)] * (T * K)
    inv = [[-1] * K for _ in range(T)]
    permuted_expert_ids = [0] * (T * K)
    permuted_token_idx  = [0] * (T * K)
    permuted_slot_idx   = [0] * (T * K)
    permuted_weights    = [0.0] * (T * K)
    permuted_expert_outputs = [[0.0] * H for _ in range(T * K)]

    for t in range(T):
        for k in range(K):
            counts[expert_ids[t][k]] += 1

    for e in range(num_experts):
        offsets[e + 1] = counts[e] + offsets[e]

    entries = []
    for t in range(T):
        for k in range(K):
            entries.append((expert_ids[t][k], t, k))
    entries.sort()

    for p, (e, t, k) in enumerate(entries):
        perm[p] = (t, k)
        inv[t][k] = p
        permuted_expert_ids[p] = e
        permuted_token_idx[p]  = t
        permuted_slot_idx[p]   = k
        permuted_weights[p]    = routing_weights[t][k]
        permuted_expert_outputs[p] = list(expert_outputs[t][k])

    y = [[0.0] * H for _ in range(T)]
    for t in range(T):
        for k in range(K):
            p = inv[t][k]
            w = routing_weights[t][k]
            for h in range(H):
                y[t][h] += w * permuted_expert_outputs[p][h]
                
    layout = {
        "counts": counts,
        "offsets": offsets,
        "perm": perm,
        "inv": inv,
        "permuted_expert_ids": permuted_expert_ids,
        "permuted_token_idx": permuted_token_idx,
        "permuted_slot_idx": permuted_slot_idx,
        "permuted_weights": permuted_weights,
        "permuted_expert_outputs": permuted_expert_outputs,
    }
    return y, layout