import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

ALLOWED_DTYPES = {"float16", "bfloat16", "float32", "float64"}


def load_fixture(name: str) -> dict[str, Any]:
    with (FIXTURES / f"{name}.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_number_list(values: Any, expected_len: int, where: str) -> None:
    assert isinstance(values, list), f"{where} 必须是 list，实际={type(values).__name__}"
    assert len(values) == expected_len, f"{where} 长度={len(values)} != {expected_len}"
    assert all(_is_number(v) and math.isfinite(v) for v in values), (
        f"{where} 含非数值或非有限值"
    )


def validate_case(data: dict[str, Any]) -> None:
    """校验 fixture 的标量、路由、输出、counts/offsets、perm/inv 和 permuted 元数据。"""
    _validate_scalars(data)
    _validate_routing(data)
    _validate_expert_outputs(data)
    _validate_expected_y(data)
    _validate_counts_offsets(data)
    _validate_perm_inv(data)
    _validate_permuted(data)


def _validate_scalars(data: dict[str, Any]) -> None:
    assert "T" in data, "缺少字段 T"
    assert _is_int(data["T"]) and data["T"] >= 0, (
        f"T 必须是非负 int，实际={data.get('T')!r}"
    )
    for key in ("H", "E", "K"):
        assert key in data, f"缺少字段 {key}"
        assert _is_int(data[key]), f"{key} 必须是 int，实际={type(data[key]).__name__}"
        assert data[key] > 0, f"{key} 必须 > 0，实际={data[key]}"

    T, E, K = data["T"], data["E"], data["K"]
    assert K <= E, f"K={K} 不能大于 E={E}"
    assert isinstance(data.get("name"), str) and data["name"], "name 必须是非空字符串"
    assert isinstance(data.get("norm_topk_prob"), bool), "norm_topk_prob 必须是 bool"
    assert data.get("dtype") in ALLOWED_DTYPES, (
        f"dtype={data.get('dtype')!r} 不在 {sorted(ALLOWED_DTYPES)}"
    )
    assert data.get("accum_dtype") in ALLOWED_DTYPES, (
        f"accum_dtype={data.get('accum_dtype')!r} 不在 {sorted(ALLOWED_DTYPES)}"
    )
    assert isinstance(data.get("slot_order"), str) and data["slot_order"], (
        "slot_order 必须是非空字符串"
    )


def _validate_routing(data: dict[str, Any]) -> None:
    T, E, K = data["T"], data["E"], data["K"]
    rw = data["routing_weights"]
    eids = data["expert_ids"]

    assert isinstance(rw, list) and len(rw) == T, (
        f"len(routing_weights)={len(rw)} != T={T}"
    )
    assert isinstance(eids, list) and len(eids) == T, (
        f"len(expert_ids)={len(eids)} != T={T}"
    )

    for t in range(T):
        assert isinstance(rw[t], list) and len(rw[t]) == K, (
            f"routing_weights[{t}] 长度={len(rw[t])} != K={K}"
        )
        assert isinstance(eids[t], list) and len(eids[t]) == K, (
            f"expert_ids[{t}] 长度={len(eids[t])} != K={K}"
        )

        for j in range(K):
            e = eids[t][j]
            assert _is_int(e), (
                f"expert_ids[{t}][{j}] 必须是 int，实际={type(e).__name__}"
            )
            assert 0 <= e < E, f"expert_ids[{t}][{j}]={e} 越界，应在 [0, {E})"

            a = rw[t][j]
            assert _is_number(a) and math.isfinite(a), (
                f"routing_weights[{t}][{j}] 必须是有限数值"
            )
            assert 0.0 <= a <= 1.0, f"routing_weights[{t}][{j}]={a} 应在 [0, 1]"

        assert len(set(eids[t])) == K, (
            f"expert_ids[{t}] 的 top-k 专家不互异: {eids[t]}"
        )
        weight_sum = sum(rw[t])
        if data["norm_topk_prob"]:
            assert math.isclose(weight_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6), (
                f"norm_topk_prob=true 时 t={t} 的权重和应≈1，实际={weight_sum}"
            )
        else:
            assert weight_sum <= 1.0 + 1e-6, (
                f"norm_topk_prob=false 时 t={t} 的权重和应≤1，实际={weight_sum}"
            )


def _validate_expert_outputs(data: dict[str, Any]) -> None:
    T, H, K = data["T"], data["H"], data["K"]
    eo = data["expert_outputs"]

    assert isinstance(eo, list) and len(eo) == T, (
        f"len(expert_outputs)={len(eo)} != T={T}"
    )
    for t in range(T):
        assert isinstance(eo[t], list) and len(eo[t]) == K, (
            f"expert_outputs[{t}] 长度={len(eo[t])} != K={K}"
        )
        for j in range(K):
            _check_number_list(eo[t][j], H, f"expert_outputs[{t}][{j}]")


def _validate_expected_y(data: dict[str, Any]) -> None:
    T, H = data["T"], data["H"]
    expected_y = data["expected_y"]

    assert isinstance(expected_y, list) and len(expected_y) == T, (
        f"len(expected_y)={len(expected_y)} != T={T}"
    )
    for t in range(T):
        _check_number_list(expected_y[t], H, f"expected_y[{t}]")


def _validate_counts_offsets(data: dict[str, Any]) -> None:
    T, E, K = data["T"], data["E"], data["K"]
    counts = data["counts"]
    offsets = data["offsets"]

    assert isinstance(counts, list) and len(counts) == E, (
        f"len(counts)={len(counts)} != E={E}"
    )
    assert all(_is_int(c) and c >= 0 for c in counts), "counts 必须是非负 int"
    assert sum(counts) == T * K, f"sum(counts)={sum(counts)} != T*K={T * K}"

    assert isinstance(offsets, list) and len(offsets) == E + 1, (
        f"len(offsets)={len(offsets)} != E+1={E + 1}"
    )
    assert all(_is_int(o) and o >= 0 for o in offsets), "offsets 必须是非负 int"
    assert offsets[0] == 0, f"offsets[0]={offsets[0]} != 0"
    assert offsets[-1] == T * K, f"offsets[-1]={offsets[-1]} != T*K={T * K}"

    for e in range(E):
        assert offsets[e + 1] - offsets[e] == counts[e], (
            f"offsets[{e + 1}]-offsets[{e}]={offsets[e + 1] - offsets[e]} "
            f"!= counts[{e}]={counts[e]}"
        )

    hist = [0] * E
    for t in range(T):
        for j in range(K):
            hist[data["expert_ids"][t][j]] += 1
    assert hist == counts, f"counts 与 expert_ids 直方图不一致: {counts} vs {hist}"


def _validate_perm_inv(data: dict[str, Any]) -> None:
    T, K = data["T"], data["K"]
    total = T * K
    perm = data["perm"]
    inv = data["inv"]

    assert isinstance(perm, list) and len(perm) == total, (
        f"len(perm)={len(perm)} != T*K={total}"
    )
    seen: set[tuple[int, int]] = set()
    for p, pair in enumerate(perm):
        assert isinstance(pair, (list, tuple)) and len(pair) == 2, (
            f"perm[{p}] 必须是长度为 2 的 (t, j)，实际={pair!r}"
        )
        t, j = pair
        assert _is_int(t) and _is_int(j), f"perm[{p}] 的 t/j 必须是 int"
        assert 0 <= t < T and 0 <= j < K, f"perm[{p}]=({t}, {j}) 越界"
        assert (t, j) not in seen, f"perm 中重复出现 ({t}, {j})"
        seen.add((t, j))

    expected_pairs = {(t, j) for t in range(T) for j in range(K)}
    assert seen == expected_pairs, (
        f"perm 未覆盖全部 (t, j)：缺少 {sorted(expected_pairs - seen)}"
    )

    assert isinstance(inv, list) and len(inv) == T, (
        f"len(inv)={len(inv)} != T={T}"
    )
    for t in range(T):
        assert isinstance(inv[t], list) and len(inv[t]) == K, (
            f"inv[{t}] 长度={len(inv[t])} != K={K}"
        )
        for j in range(K):
            p = inv[t][j]
            assert _is_int(p) and 0 <= p < total, (
                f"inv[{t}][{j}]={p} 越界，应在 [0, {total})"
            )
            assert list(perm[p]) == [t, j], (
                f"perm[inv[{t}][{j}]]={perm[p]} != [{t}, {j}]"
            )

    for p, (t, j) in enumerate(perm):
        assert inv[t][j] == p, f"inv[perm[{p}]]={inv[t][j]} != {p}"


def _validate_permuted(data: dict[str, Any]) -> None:
    T, H, E, K = data["T"], data["H"], data["E"], data["K"]
    total = T * K
    perm = data["perm"]

    pei = data["permuted_expert_ids"]
    pti = data["permuted_token_idx"]
    psi = data["permuted_slot_idx"]
    pw = data["permuted_weights"]
    peo = data["permuted_expert_outputs"]

    for name, arr in (
        ("permuted_expert_ids", pei),
        ("permuted_token_idx", pti),
        ("permuted_slot_idx", psi),
        ("permuted_weights", pw),
    ):
        assert isinstance(arr, list) and len(arr) == total, (
            f"len({name})={len(arr)} != T*K={total}"
        )

    assert isinstance(peo, list) and len(peo) == total, (
        f"len(permuted_expert_outputs)={len(peo)} != T*K={total}"
    )

    for p in range(total):
        t, j = perm[p]

        assert _is_int(pei[p]) and 0 <= pei[p] < E, (
            f"permuted_expert_ids[{p}]={pei[p]} 越界，应在 [0, {E})"
        )
        assert pei[p] == data["expert_ids"][t][j], (
            f"permuted_expert_ids[{p}]={pei[p]} != expert_ids[{t}][{j}]="
            f"{data['expert_ids'][t][j]}"
        )
        assert _is_int(pti[p]) and pti[p] == t, (
            f"permuted_token_idx[{p}]={pti[p]} != t={t}"
        )
        assert _is_int(psi[p]) and psi[p] == j, (
            f"permuted_slot_idx[{p}]={psi[p]} != j={j}"
        )

        assert _is_number(pw[p]) and math.isfinite(pw[p]), (
            f"permuted_weights[{p}] 必须是有限数值"
        )
        assert pw[p] == data["routing_weights"][t][j], (
            f"permuted_weights[{p}]={pw[p]} != routing_weights[{t}][{j}]="
            f"{data['routing_weights'][t][j]}"
        )

        _check_number_list(peo[p], H, f"permuted_expert_outputs[{p}]")
        assert peo[p] == data["expert_outputs"][t][j], (
            f"permuted_expert_outputs[{p}] 与 expert_outputs[{t}][{j}] 不一致"
        )

    hist = [0] * E
    for e in pei:
        hist[e] += 1
    assert hist == data["counts"], (
        f"permuted_expert_ids 直方图={hist} != counts={data['counts']}"
    )

    for e in range(E):
        for p in range(data["offsets"][e], data["offsets"][e + 1]):
            assert pei[p] == e, (
                f"专家 {e} 的区间 [{data['offsets'][e]}, {data['offsets'][e + 1]}) "
                f"内 p={p} 的 expert_id={pei[p]}"
            )
