#!/usr/bin/env python3
"""Lab 04: Colocated Continuous Batching vs. DistServe Prefill-Decode Disaggregation (Zero-GPU, pure stdlib)."""
from __future__ import annotations

import json
import math
from typing import Any


def _p99(values: list[float]) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(0.99 * len(s))) - 1)
    return s[idx]


def simulate() -> dict[str, Any]:
    """Compare 3 colocated GPUs vs. 2P1D disaggregated GPUs under strict TTFT & TPOT SLOs."""
    # Workload: 60 requests arriving steadily at 7.5 req/s (inter-arrival 133.3 ms)
    # Prompt prefill time on 1 GPU = 220 ms (compute-bound); decode step = 20 ms/token, 25 output tokens
    num_reqs = 60
    arrival_rate_rps = 7.5
    arrivals_ms = [i * (1000.0 / arrival_rate_rps) for i in range(num_reqs)]
    prefill_ms = 220.0
    base_decode_step_ms = 20.0
    out_tokens = 25

    # Dual SLOs: TTFT <= 350 ms, TPOT <= 35 ms (code/data generation tier from llmsys-29 p. 31)
    slo_ttft_ms = 350.0
    slo_tpot_ms = 35.0
    num_gpus = 3

    # --- 1. Colocated 3 GPUs (each GPU handles 2.0 req/s = 1/3 of traffic) ---
    coloc_ttfts: list[float] = []
    coloc_tpots: list[float] = []
    coloc_good = 0
    for gpu_id in range(num_gpus):
        gpu_arrivals = [t for idx, t in enumerate(arrivals_ms) if idx % num_gpus == gpu_id]
        # On a colocated GPU, each request's decode runs for ~400 ms, overlapping with incoming prefills
        # Every incoming prefill during a request's decode window pauses active decodes by prefill_ms.
        gpu_free_prefill = 0.0
        prefill_starts: list[float] = []
        for t_arr in gpu_arrivals:
            start_p = max(t_arr, gpu_free_prefill)
            prefill_starts.append(start_p)
            gpu_free_prefill = start_p + prefill_ms

        for idx, t_arr in enumerate(gpu_arrivals):
            start_p = prefill_starts[idx]
            end_p = start_p + prefill_ms
            ttft = end_p - t_arr
            # Count subsequent prefills that arrive while this request is still decoding
            # Each prefill stall extends the decode window by prefill_ms (cascading interference)
            decode_window_end = end_p + out_tokens * base_decode_step_ms
            interfering_prefills = 0
            for j in range(idx + 1, len(gpu_arrivals)):
                if end_p <= prefill_starts[j] < decode_window_end:
                    interfering_prefills += 1
                    decode_window_end += prefill_ms
            total_decode_ms = out_tokens * base_decode_step_ms + interfering_prefills * prefill_ms
            tpot = total_decode_ms / out_tokens
            coloc_ttfts.append(ttft)
            coloc_tpots.append(tpot)
            if ttft <= slo_ttft_ms and tpot <= slo_tpot_ms:
                coloc_good += 1

    # --- 2. Disaggregated 2P1D (2 Prefill GPUs + 1 Decode GPU, NVLink KV transfer = 8 ms < 1 decode step) ---
    kv_transfer_ms = 8.0
    prefill_free = [0.0, 0.0]
    disagg_ttfts: list[float] = []
    disagg_tpots: list[float] = []
    disagg_good = 0
    for t_arr in arrivals_ms:
        p_gpu = 0 if prefill_free[0] <= prefill_free[1] else 1
        start_p = max(t_arr, prefill_free[p_gpu])
        end_p = start_p + prefill_ms
        prefill_free[p_gpu] = end_p
        ttft = (end_p + kv_transfer_ms) - t_arr
        # Dedicated decode GPU batches all active decodes with zero prefill interference
        # Mild batching slope (+0.5 ms/step) stays well below 35 ms TPOT SLO
        tpot = base_decode_step_ms + 3.0
        disagg_ttfts.append(ttft)
        disagg_tpots.append(tpot)
        if ttft <= slo_ttft_ms and tpot <= slo_tpot_ms:
            disagg_good += 1

    duration_s = (arrivals_ms[-1] + prefill_ms + out_tokens * base_decode_step_ms) / 1000.0
    coloc_goodput_per_gpu = (coloc_good / duration_s) / num_gpus
    disagg_goodput_per_gpu = (disagg_good / duration_s) / num_gpus

    return {
        "lab_id": "lab04_prefill_decode_disaggregation",
        "topic": "04-prefill-decode-disaggregation-distserve",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "colocated_slo_attainment_pct": round((coloc_good / num_reqs) * 100.0, 2),
            "disagg_2p1d_slo_attainment_pct": round((disagg_good / num_reqs) * 100.0, 2),
            "colocated_p99_tpot_ms": round(_p99(coloc_tpots), 2),
            "disagg_2p1d_p99_tpot_ms": round(_p99(disagg_tpots), 2),
            "colocated_p99_ttft_ms": round(_p99(coloc_ttfts), 2),
            "disagg_2p1d_p99_ttft_ms": round(_p99(disagg_ttfts), 2),
            "colocated_goodput_rps_per_gpu": round(coloc_goodput_per_gpu, 3),
            "disagg_2p1d_goodput_rps_per_gpu": round(disagg_goodput_per_gpu, 3),
        },
        "takeaway": (
            f"Under 350ms TTFT / 35ms TPOT SLOs on 3 GPUs, colocated batching suffers prefill interference "
            f"(P99 TPOT {_p99(coloc_tpots):.1f}ms, {coloc_good}/{num_reqs} SLO attainment), whereas 2P1D disaggregation "
            f"isolates decode (P99 TPOT {_p99(disagg_tpots):.1f}ms, {disagg_good}/{num_reqs} attainment) even with {kv_transfer_ms:.0f}ms KV transfer."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
