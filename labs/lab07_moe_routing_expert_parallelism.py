#!/usr/bin/env python3
"""Lab 07: MoE Routing & Tensor-Expert Parallelism (boundary_constraint).

Deterministic pure-stdlib Zero-GPU model of Expert Parallelism (EP):
  - Simulates routing a batch of token-expert assignments across EP ranks under
    uniform (balanced) vs. skewed (Zipf-like) expert popularity
  - Measures synchronous straggler compute latency (max rank load / mean rank load)
  - Evaluates capacity-factor capping (bounding straggler latency at the cost of dropped tokens)
  - Compares flat all-to-all (linear in EP devices, llmsys-17-moe Page 24) vs.
    hierarchical / group-limited all-to-all communication overhead.
"""
from __future__ import annotations

import json
import math
from typing import Any


def _zipf_weights(n: int, s: float) -> list[float]:
    raw = [1.0 / ((i + 1) ** s) for i in range(n)]
    total = sum(raw)
    return [w / total for w in raw]


def _evaluate_ep_regime(
    ep_ranks: int,
    total_assignments: int,
    skew_s: float,
    capacity_factor: float | None,
    compute_us_per_token: float = 0.8,
    hierarchical_a2a: bool = False,
) -> dict[str, Any]:
    weights = _zipf_weights(ep_ranks, skew_s)
    mean_load = total_assignments / ep_ranks
    raw_loads = [round(total_assignments * w) for w in weights]
    # Adjust rank 0 by rounding delta so total is exact
    raw_loads[0] += total_assignments - sum(raw_loads)

    if capacity_factor is None:
        cap = total_assignments
    else:
        cap = max(1, int(math.floor(capacity_factor * mean_load)))

    served_loads = [min(ld, cap) for ld in raw_loads]
    dropped = sum(max(0, ld - cap) for ld in raw_loads)
    drop_rate_pct = (dropped / total_assignments) * 100.0

    max_served = max(served_loads)
    straggler_ratio = max_served / mean_load
    compute_ms = (max_served * compute_us_per_token) / 1000.0

    # All-to-all collective latency: flat grows linearly with EP ranks (llmsys-17-moe Page 24);
    # hierarchical/group-limited scales sub-linearly via intra-node + inter-node staging.
    if hierarchical_a2a:
        a2a_ms = 0.25 + 0.06 * math.log2(max(2, ep_ranks)) * 2.0
    else:
        a2a_ms = 0.25 + 0.045 * ep_ranks

    total_layer_ms = compute_ms + a2a_ms
    return {
        "ep_ranks": ep_ranks,
        "skew_s": skew_s,
        "capacity_factor": capacity_factor,
        "hierarchical_a2a": hierarchical_a2a,
        "mean_tokens_per_rank": round(mean_load, 1),
        "max_tokens_served": max_served,
        "straggler_ratio": round(straggler_ratio, 2),
        "drop_rate_pct": round(drop_rate_pct, 2),
        "compute_ms": round(compute_ms, 3),
        "all_to_all_ms": round(a2a_ms, 3),
        "total_layer_ms": round(total_layer_ms, 3),
    }


def simulate() -> dict[str, Any]:
    # 16 EP ranks, 4,096 tokens * top-8 activated experts = 32,768 token-expert assignments
    ep_ranks = 16
    total_assignments = 4_096 * 8

    uniform_flat = _evaluate_ep_regime(ep_ranks, total_assignments, skew_s=0.0, capacity_factor=None, hierarchical_a2a=False)
    skewed_uncapped = _evaluate_ep_regime(ep_ranks, total_assignments, skew_s=0.9, capacity_factor=None, hierarchical_a2a=False)
    skewed_cap_1_25 = _evaluate_ep_regime(ep_ranks, total_assignments, skew_s=0.9, capacity_factor=1.25, hierarchical_a2a=False)
    skewed_cap_1_50 = _evaluate_ep_regime(ep_ranks, total_assignments, skew_s=0.9, capacity_factor=1.50, hierarchical_a2a=False)
    uniform_hier = _evaluate_ep_regime(ep_ranks, total_assignments, skew_s=0.0, capacity_factor=None, hierarchical_a2a=True)

    # Scaling sweep across EP = 8, 16, 32, 64 showing flat vs hierarchical all-to-all boundary
    scaling_sweep = []
    for ranks in (8, 16, 32, 64):
        f_res = _evaluate_ep_regime(ranks, total_assignments, skew_s=0.0, capacity_factor=None, hierarchical_a2a=False)
        h_res = _evaluate_ep_regime(ranks, total_assignments, skew_s=0.0, capacity_factor=None, hierarchical_a2a=True)
        scaling_sweep.append(
            {
                "ep_ranks": ranks,
                "flat_a2a_ms": f_res["all_to_all_ms"],
                "hier_a2a_ms": h_res["all_to_all_ms"],
                "flat_total_ms": f_res["total_layer_ms"],
                "hier_total_ms": h_res["total_layer_ms"],
            }
        )

    assert skewed_uncapped["straggler_ratio"] > 3.0
    assert skewed_cap_1_25["total_layer_ms"] < skewed_uncapped["total_layer_ms"]
    assert skewed_cap_1_25["drop_rate_pct"] > skewed_cap_1_50["drop_rate_pct"] > 0.0
    assert uniform_hier["all_to_all_ms"] < uniform_flat["all_to_all_ms"]

    return {
        "lab_id": "lab07_moe_routing_expert_parallelism",
        "slug": "07-moe-routing-and-tensor-expert-parallelism",
        "title": "MoE Expert Parallelism: Straggler Skew, Capacity Factor, and All-to-All Scaling",
        "fundamental_limit": "boundary_constraint",
        "status": "pass",
        "metrics": {
            "uniform_layer_ms": uniform_flat["total_layer_ms"],
            "skewed_uncapped_straggler_ratio": skewed_uncapped["straggler_ratio"],
            "skewed_uncapped_layer_ms": skewed_uncapped["total_layer_ms"],
            "skewed_cap_1_25_layer_ms": skewed_cap_1_25["total_layer_ms"],
            "skewed_cap_1_25_drop_rate_pct": skewed_cap_1_25["drop_rate_pct"],
            "ep64_flat_vs_hier_a2a_ratio": round(
                scaling_sweep[-1]["flat_a2a_ms"] / scaling_sweep[-1]["hier_a2a_ms"], 2
            ),
        },
        "regimes": {
            "uniform_flat": uniform_flat,
            "uniform_hierarchical": uniform_hier,
            "skewed_uncapped": skewed_uncapped,
            "skewed_cap_1_25": skewed_cap_1_25,
            "skewed_cap_1_50": skewed_cap_1_50,
        },
        "scaling_sweep": scaling_sweep,
        "takeaway": (
            f"Under Zipf skew (s=0.9) across {ep_ranks} EP ranks, the hottest expert receives "
            f"{skewed_uncapped['straggler_ratio']}x average load, inflating layer latency from "
            f"{uniform_flat['total_layer_ms']} ms to {skewed_uncapped['total_layer_ms']} ms; "
            f"capping at 1.25x cuts latency to {skewed_cap_1_25['total_layer_ms']} ms but drops "
            f"{skewed_cap_1_25['drop_rate_pct']}% of token assignments."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
