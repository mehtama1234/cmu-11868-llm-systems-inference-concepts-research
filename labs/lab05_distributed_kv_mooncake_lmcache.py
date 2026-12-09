#!/usr/bin/env python3
"""Lab 05: Distributed KV Cache Pools — Mooncake & LMCache (waiting_or_movement).

Deterministic pure-stdlib Zero-GPU analytical model comparing:
  - Local GPU prefill recomputation time
  - Remote KV cache transfer latency across network tiers (10 Gbps TCP, 87 GB/s 4x200G RoCE,
    190 GB/s 8x400G RoCE — calibrated to llmsys-28-mooncake Page 25 for 40 GB / 128k-token Llama3-70B KV)
  - Optional CacheGen 4x compression (llmsys-27-lmcache Page 29: 3-10x range)
  - Expected TTFT and GPU prefill compute saved across cache hit rates 0%..90%.
"""
from __future__ import annotations

import json
from typing import Any


def _transfer_time_ms(kv_gb: float, bw_gbps: float, fixed_overhead_ms: float = 1.5) -> float:
    return fixed_overhead_ms + (kv_gb / bw_gbps) * 1000.0


def simulate() -> dict[str, Any]:
    # Calibrated to llmsys-28-mooncake Page 25: 40 GB KV cache for 128k tokens (Llama3-70B)
    # => 40 GB / 128,000 tokens = 0.0003125 GB/tok (~320 KB/tok).
    # Evaluate a 32,768-token shared context prefix + 256-token new query.
    prefix_tokens = 32_768
    new_query_tokens = 256
    kv_gb_per_token = 40.0 / 128_000.0
    prefix_kv_gb = prefix_tokens * kv_gb_per_token  # 10.24 GB

    # Reference local GPU prefill throughput (effective tokens/sec on 8-GPU node for 70B model)
    prefill_tok_per_s = 12_000.0
    full_recompute_ms = ((prefix_tokens + new_query_tokens) / prefill_tok_per_s) * 1000.0
    new_query_only_ms = (new_query_tokens / prefill_tok_per_s) * 1000.0

    # Bandwidth crossover where transfer_time(prefix) == recompute_time(prefix)
    prefix_recompute_ms = (prefix_tokens / prefill_tok_per_s) * 1000.0
    crossover_bw_gbps = prefix_kv_gb / (prefix_recompute_ms / 1000.0)

    tiers = {
        "slow_tcp_1_25GBs": {"bw_gbps": 1.25, "compression": 1.0},
        "roce_4x200g_87GBs": {"bw_gbps": 87.0, "compression": 1.0},
        "roce_8x400g_190GBs": {"bw_gbps": 190.0, "compression": 1.0},
        "slow_tcp_with_cachegen_4x": {"bw_gbps": 1.25, "compression": 4.0},
    }

    tier_results: dict[str, Any] = {}
    for name, cfg in tiers.items():
        eff_kv_gb = prefix_kv_gb / cfg["compression"]
        # Add modest GPU decompression overhead when compression > 1
        decomp_ms = 12.0 if cfg["compression"] > 1.0 else 0.0
        fetch_ms = _transfer_time_ms(eff_kv_gb, cfg["bw_gbps"]) + decomp_ms
        hit_ttft_ms = fetch_ms + new_query_only_ms
        beats_recompute = hit_ttft_ms < full_recompute_ms
        tier_results[name] = {
            "bw_gbps": cfg["bw_gbps"],
            "compression_ratio": cfg["compression"],
            "fetch_ms": round(fetch_ms, 2),
            "hit_ttft_ms": round(hit_ttft_ms, 2),
            "speedup_on_hit": round(full_recompute_ms / hit_ttft_ms, 2),
            "beats_local_recompute": beats_recompute,
        }

    # Hit-rate sweep on Mooncake 8x400G RoCE (190 GB/s)
    roce_hit_ttft_ms = tier_results["roce_8x400g_190GBs"]["hit_ttft_ms"]
    hit_rate_sweep = []
    for hr in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        expected_ttft_ms = hr * roce_hit_ttft_ms + (1.0 - hr) * full_recompute_ms
        compute_saved_pct = hr * (prefix_tokens / (prefix_tokens + new_query_tokens)) * 100.0
        hit_rate_sweep.append(
            {
                "hit_rate": hr,
                "expected_ttft_ms": round(expected_ttft_ms, 2),
                "ttft_speedup": round(full_recompute_ms / expected_ttft_ms, 2),
                "prefill_compute_saved_pct": round(compute_saved_pct, 1),
            }
        )

    assert not tier_results["slow_tcp_1_25GBs"]["beats_local_recompute"]
    assert tier_results["roce_4x200g_87GBs"]["beats_local_recompute"]
    assert tier_results["roce_8x400g_190GBs"]["beats_local_recompute"]

    return {
        "lab_id": "lab05_distributed_kv_mooncake_lmcache",
        "slug": "05-distributed-kv-pools-mooncake-lmcache",
        "title": "Distributed KV Cache Pools: Transfer vs. Recomputation Crossover",
        "fundamental_limit": "waiting_or_movement",
        "status": "pass",
        "metrics": {
            "full_recompute_ttft_ms": round(full_recompute_ms, 2),
            "crossover_bw_gbps": round(crossover_bw_gbps, 2),
            "roce_190GBs_hit_ttft_ms": roce_hit_ttft_ms,
            "roce_190GBs_hit_speedup": tier_results["roce_8x400g_190GBs"]["speedup_on_hit"],
            "slow_tcp_hit_speedup": tier_results["slow_tcp_1_25GBs"]["speedup_on_hit"],
            "expected_ttft_ms_at_70pct_hit": hit_rate_sweep[4]["expected_ttft_ms"],
        },
        "tiers": tier_results,
        "hit_rate_sweep": hit_rate_sweep,
        "takeaway": (
            f"For a {prefix_tokens}-token prefix ({prefix_kv_gb:.2f} GB KV), remote KV reuse only beats "
            f"local prefill recomputation ({full_recompute_ms:.1f} ms) above {crossover_bw_gbps:.2f} GB/s; "
            f"190 GB/s RoCE delivers {tier_results['roce_8x400g_190GBs']['speedup_on_hit']}x faster TTFT on cache hits, "
            f"whereas 1.25 GB/s TCP is slower than recomputing."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
