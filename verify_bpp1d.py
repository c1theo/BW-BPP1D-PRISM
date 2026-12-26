#!/usr/bin/env python3
"""
Independent Zero-Trust Verifier for 1D Bin Packing Problem (1D-BPP) Certificates.
Verifies:
  1. Every item i in {0..n-1} is assigned to EXACTLY ONE bin (no missing, no duplicate, no OOB).
  2. Every non-empty bin has exact integer load sum_{i in B} w_i <= C (zero capacity violation).
  3. Exact bin count matches claimed_bins (0 drift).
  4. Claimed lower bound (L2 / DFF) satisfies claimed_lb <= verified_bins (and <= opt when opt is known).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class BPP1DInstance:
    name: str
    n: int
    capacity: int
    weights: List[int]
    opt: Optional[int] = None


def parse_bpp1d(path: Path, opt: Optional[int] = None) -> BPP1DInstance:
    toks = path.read_text(encoding="utf-8").split()
    n = int(toks[0])
    cap = int(toks[1])
    weights = [int(toks[2 + i]) for i in range(n)]
    assert len(weights) == n, f"Expected {n} items in {path}, got {len(weights)}"
    for w in weights:
        assert 1 <= w <= cap, f"Invalid weight {w} vs cap {cap} in {path}"
    return BPP1DInstance(name=path.stem, n=n, capacity=cap, weights=weights, opt=opt)


def verify_bpp1d_solution(
    inst: BPP1DInstance,
    bins: List[List[int]],
    claimed_bins: Optional[int] = None,
    claimed_lb: Optional[int] = None,
) -> Dict:
    errors: List[str] = []
    if not isinstance(bins, list) or len(bins) == 0:
        errors.append("Empty or non-list bins")
        return {"valid": False, "errors": errors, "verified_bins": 0, "max_load": 0}

    seen = [False] * inst.n
    non_empty = 0
    max_load = 0
    total_assigned = 0

    for b_idx, b in enumerate(bins):
        if not isinstance(b, list):
            errors.append(f"Bin {b_idx} is not a list")
            continue
        if len(b) == 0:
            errors.append(f"Bin {b_idx} is empty")
            continue
        non_empty += 1
        load = 0
        for item in b:
            if not isinstance(item, int) or isinstance(item, bool):
                errors.append(f"Non-integer item {item} in bin {b_idx}")
                continue
            if item < 0 or item >= inst.n:
                errors.append(f"Out-of-range item {item} in bin {b_idx}")
                continue
            if seen[item]:
                errors.append(f"Duplicate item {item} in bin {b_idx}")
                continue
            seen[item] = True
            total_assigned += 1
            load += inst.weights[item]
        if load > inst.capacity:
            errors.append(f"Capacity violation in bin {b_idx}: load={load} > cap={inst.capacity}")
        if load > max_load:
            max_load = load

    if total_assigned != inst.n:
        errors.append(f"Assigned {total_assigned} items, expected {inst.n}")

    verified_bins = non_empty
    if claimed_bins is not None and verified_bins != claimed_bins:
        errors.append(f"Bin count drift: verified={verified_bins} != claimed={claimed_bins}")

    l1_lb = (sum(inst.weights) + inst.capacity - 1) // inst.capacity
    if verified_bins < l1_lb:
        errors.append(f"Impossible bin count {verified_bins} < L1={l1_lb}")

    if claimed_lb is not None:
        if not isinstance(claimed_lb, int) or claimed_lb > verified_bins:
            errors.append(f"Invalid lower bound: claimed_lb={claimed_lb} > verified_bins={verified_bins}")
        if inst.opt is not None and claimed_lb > inst.opt:
            errors.append(f"Invalid lower bound: claimed_lb={claimed_lb} > exact opt={inst.opt}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "verified_bins": verified_bins,
        "max_load": max_load,
        "l1_lb": l1_lb,
    }
