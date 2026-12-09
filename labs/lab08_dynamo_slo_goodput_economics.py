#!/usr/bin/env python3
"""Lab 08: NVIDIA Dynamo & SLO Goodput Economics (incentive_or_proxy_gap).

Deterministic pure-stdlib Zero-GPU queueing & economics model comparing:
  - Co-located serving (prefill + decode sharing the same 8-GPU pool)
  - Disaggregated serving (separate Prefill and Decode pools + KV transfer, inspired by
    NVIDIA Dynamo / DistServe in llmsys-26-dynamo Pages 25-40)
across increasing request arrival rates under strict interactive SLOs
(TTFT <= 300 ms, TPOT <= 25 ms). Exposes the exact regime where co-located raw
throughput keeps rising while SLO goodput collapses and $/M good tokens spikes.
"""
from __future__ import annotations

import json
from typing import Any


def _eval_architecture(
    mode: str,
    arrival_rps: float,
    isl: int,
    osl: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    cluster_cost_per_hr: float,
) -> dict[str, Any]:
    total_tokens_per_req = isl + osl

    if mode == "colocated":
        # 8 co-located GPUs: prefill and decode share compute/memory queues.
        # Higher arrival rate increases batch size (raising raw throughput) but
        # long prefills inject interference spikes into decode TPOT.
        max_capacity_rps = 14.0
        util = min(0.98, arrival_rps / max_capacity_rps)
        served_rps = min(arrival_rps, max_capacity_rps)
        queue_delay_ms = 45.0 * (util / (1.0 - util + 0.08))
        ttft_ms = 120.0 + queue_delay_ms
        # Prefill-decode interference grows steeply with concurrent prefill arrivals
        interference_ms = 2.4 * arrival_rps
        tpot_ms = 11.0 + 0.8 * (arrival_rps ** 1.15) + interference_ms * 0.45
    elif mode == "disaggregated":
        # 8 GPUs split into 3 Prefill + 5 Decode with KV-aware routing (2x prefill reuse boost
        # on shared prefixes, llmsys-26-dynamo Page 37) and fast NIXL KV transfer (18 ms).
        max_prefill_rps = 13.5
        max_decode_rps = 13.0
        served_rps = min(arrival_rps, max_prefill_rps, max_decode_rps)
        p_util = min(0.96, arrival_rps / max_prefill_rps)
        d_util = min(0.96, arrival_rps / max_decode_rps)
        kv_transfer_ms = 18.0
        ttft_ms = 75.0 + kv_transfer_ms + 30.0 * (p_util / (1.0 - p_util + 0.12))
        # No prefill interference on decode GPUs; TPOT stays tightly bounded until decode saturates
        tpot_ms = 10.5 + 8.5 * (d_util ** 1.6)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Smooth SLO compliance fraction around p95 tail (deterministic logistic-free piecewise ramp)
    ttft_margin = (ttft_slo_ms - ttft_ms) / ttft_slo_ms
    tpot_margin = (tpot_slo_ms - tpot_ms) / tpot_slo_ms
    worst_margin = min(ttft_margin, tpot_margin)
    if worst_margin >= 0.0:
        slo_pass_ratio = 1.0
    elif worst_margin <= -0.6:
        slo_pass_ratio = 0.05
    else:
        # Linear collapse from 1.0 at margin=0 to 0.05 at margin=-0.6
        slo_pass_ratio = 1.0 + (worst_margin / 0.6) * 0.95

    raw_tok_s = served_rps * total_tokens_per_req
    goodput_rps = served_rps * slo_pass_ratio
    good_tok_s = goodput_rps * total_tokens_per_req

    cost_per_sec = cluster_cost_per_hr / 3600.0
    dollars_per_m_raw = (cost_per_sec / max(1e-6, raw_tok_s)) * 1_000_000.0
    dollars_per_m_good = (cost_per_sec / max(1e-6, good_tok_s)) * 1_000_000.0

    return {
        "mode": mode,
        "arrival_rps": arrival_rps,
        "ttft_ms": round(ttft_ms, 1),
        "tpot_ms": round(tpot_ms, 1),
        "slo_pass_ratio": round(slo_pass_ratio, 3),
        "raw_tok_per_s": round(raw_tok_s, 1),
        "goodput_rps": round(goodput_rps, 2),
        "good_tok_per_s": round(good_tok_s, 1),
        "dollars_per_m_raw_tokens": round(dollars_per_m_raw, 4),
        "dollars_per_m_good_tokens": round(dollars_per_m_good, 4),
    }


def simulate() -> dict[str, Any]:
    # 8-GPU node @ $24/hr total ($3/GPU/hr), ISL=2000, OSL=300, strict interactive SLOs
    isl = 2_000
    osl = 300
    ttft_slo_ms = 300.0
    tpot_slo_ms = 25.0
    cluster_cost_per_hr = 24.0

    rates = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    colocated_curve = [
        _eval_architecture("colocated", r, isl, osl, ttft_slo_ms, tpot_slo_ms, cluster_cost_per_hr)
        for r in rates
    ]
    disagg_curve = [
        _eval_architecture("disaggregated", r, isl, osl, ttft_slo_ms, tpot_slo_ms, cluster_cost_per_hr)
        for r in rates
    ]

    # Compare at high interactive load (10 req/s)
    coloc_10 = [x for x in colocated_curve if x["arrival_rps"] == 10.0][0]
    disagg_10 = [x for x in disagg_curve if x["arrival_rps"] == 10.0][0]

    # Verify the proxy-gap phenomenon:
    # At 10 req/s, co-located raw throughput equals disaggregated raw throughput,
    # yet co-located SLO goodput collapses while disaggregated holds 100% SLO compliance.
    assert coloc_10["raw_tok_per_s"] == disagg_10["raw_tok_per_s"]
    assert disagg_10["goodput_rps"] > coloc_10["goodput_rps"] * 2.0
    assert disagg_10["dollars_per_m_good_tokens"] < coloc_10["dollars_per_m_good_tokens"]

    peak_coloc_goodput = max(x["goodput_rps"] for x in colocated_curve)
    peak_disagg_goodput = max(x["goodput_rps"] for x in disagg_curve)

    return {
        "lab_id": "lab08_dynamo_slo_goodput_economics",
        "slug": "08-nvidia-dynamo-and-slo-goodput-economics",
        "title": "NVIDIA Dynamo: Raw Throughput vs. SLO Goodput & $/M Good Tokens",
        "fundamental_limit": "incentive_or_proxy_gap",
        "status": "pass",
        "metrics": {
            "peak_colocated_goodput_rps": peak_coloc_goodput,
            "peak_disaggregated_goodput_rps": peak_disagg_goodput,
            "goodput_gain_ratio": round(peak_disagg_goodput / peak_coloc_goodput, 2),
            "at_10rps_colocated_dollars_per_m_good": coloc_10["dollars_per_m_good_tokens"],
            "at_10rps_disagg_dollars_per_m_good": disagg_10["dollars_per_m_good_tokens"],
            "at_10rps_colocated_tpot_ms": coloc_10["tpot_ms"],
            "at_10rps_disagg_tpot_ms": disagg_10["tpot_ms"],
        },
        "colocated_curve": colocated_curve,
        "disaggregated_curve": disagg_curve,
        "takeaway": (
            f"At 10 req/s, co-located and disaggregated serving post identical raw throughput "
            f"({coloc_10['raw_tok_per_s']} tok/s), but prefill-decode interference pushes co-located "
            f"TPOT to {coloc_10['tpot_ms']} ms (above the {tpot_slo_ms} ms SLO), inflating true cost "
            f"from ${disagg_10['dollars_per_m_good_tokens']}/M to ${coloc_10['dollars_per_m_good_tokens']}/M good tokens."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
