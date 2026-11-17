#!/usr/bin/env python3
"""Validate hand-case fixtures with the naive combine oracle.

Usage:
    python scripts/validate_test.py
    python scripts/validate_test.py hand_case_4t3e2
    python scripts/validate_test.py hand_case_4t3e2 hand_case_4t4e2_empty
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from tests.fixture_utils import load_fixture, validate_case  # noqa: E402
from reference.naive_combine import naive_combine  # noqa: E402

DEFAULT_FIXTURES = ("hand_case_4t3e2", "hand_case_4t4e2_empty")


def _first_mismatch(
    actual: list[list[float]],
    expected: list[list[float]],
) -> tuple[int, int] | tuple[int, None] | None:
    rows = min(len(actual), len(expected))
    for t in range(rows):
        a_row, e_row = actual[t], expected[t]
        cols = min(len(a_row), len(e_row))
        for h in range(cols):
            if a_row[h] != e_row[h]:
                return t, h
        if len(a_row) != len(e_row):
            return t, None
    if len(actual) != len(expected):
        return None, None
    return None


def _max_abs_diff(
    actual: list[list[float]],
    expected: list[list[float]],
) -> float:
    max_diff = 0.0
    rows = min(len(actual), len(expected))
    for t in range(rows):
        a_row, e_row = actual[t], expected[t]
        cols = min(len(a_row), len(e_row))
        for h in range(cols):
            max_diff = max(max_diff, abs(a_row[h] - e_row[h]))
    return max_diff


def _compare(
    name: str,
    actual: list[list[float]],
    expected: list[list[float]],
    meta: dict[str, Any],
) -> bool:
    if actual == expected:
        print(
            f"PASS {name}: T={meta['T']} K={meta['K']} H={meta['H']} "
            f"shape={len(actual)}x{len(actual[0]) if actual else 0}"
        )
        return True

    print(f"FAIL {name}: T={meta['T']} K={meta['K']} H={meta['H']}")
    print(f"  actual rows={len(actual)}, expected rows={len(expected)}")
    if actual and expected:
        print(
            f"  actual cols={[len(row) for row in actual]}, "
            f"expected cols={[len(row) for row in expected]}"
        )

    mismatch = _first_mismatch(actual, expected)
    print(f"  first mismatch: {mismatch}")
    print(f"  max_abs_diff: {_max_abs_diff(actual, expected):.6g}")

    if mismatch is not None and mismatch[0] is not None and mismatch[1] is not None:
        t, h = mismatch
        print(
            f"  actual[{t}][{h}]={actual[t][h]!r}, "
            f"expected[{t}][{h}]={expected[t][h]!r}"
        )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate fixtures with the naive combine oracle."
    )
    parser.add_argument(
        "fixtures",
        nargs="*",
        metavar="FIXTURE",
        help=f"fixture 名称（不带 .json）；默认 {', '.join(DEFAULT_FIXTURES)}",
    )
    args = parser.parse_args(argv)
    names = args.fixtures or list(DEFAULT_FIXTURES)

    failed = 0
    for name in names:
        try:
            data = load_fixture(name)
            validate_case(data)
            actual = naive_combine(
                data["routing_weights"],
                data["expert_outputs"],
            )
            if not _compare(name, actual, data["expected_y"], data):
                failed += 1
        except Exception as exc:
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
            failed += 1

    print(f"\n{len(names) - failed}/{len(names)} fixtures passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
