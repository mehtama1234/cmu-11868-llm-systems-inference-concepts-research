#!/usr/bin/env python3
"""Lab 06: Speculative Decoding & Draft Verification (feedback_or_delay).

Deterministic pure-stdlib Zero-GPU analytical model of draft-and-verify decoding:
  - Expected accepted tokens per verification step: E[T] = (1 - alpha^(k+1)) / (1 - alpha)
    (accounting for the bonus/corrected target token emitted even on rejection)
  - Step wall-clock time: k * t_draft + t_verify(k), where t_verify(k) is nearly flat
    in the memory-bandwidth-bound low-batch regime (small linear compute increment)
  - Sweeps draft length k in {1, 2, 4, 8, 12} and acceptance rate alpha in {0.3, 0.5, 0.7, 0.85, 0.9}
    to identify optimal k and the low-alpha slowdown regime.
"""
from __future__ import annotations

import json
from typing import Any


def expected_tokens_per_step(k: int, alpha: float) -> float:
    """Expected tokens emitted per target verification pass (accepted drafts + 1 target token)."""
    if abs(1.0 - alpha) < 1e-12:
        return float(k + 1)
    return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)


def simulate() -> dict[str, Any]:
    # Memory-bound baseline: target model single-token decode latency = 40.0 ms
    # Small draft model single-token latency = 2.5 ms (16x faster than target)
    # Target verification latency for k tokens in low-batch regime: 40.0 + 0.6 * k ms
    t_target_ms = 40.0
    t_draft_ms = 2.5
    verify_slope_ms_per_tok = 0.6

    draft_lengths = [1, 2, 4, 8, 12]
    alphas = [0.3, 0.5, 0.7, 0.85, 0.9]

    grid: list[dict[str, Any]] = []
    best_by_alpha: dict[str, dict[str, Any]] = {}

    for alpha in alphas:
        best_entry: dict[str, Any] | None = None
        for k in draft_lengths:
            exp_toks = expected_tokens_per_step(k, alpha)
            step_ms = k * t_draft_ms + (t_target_ms + verify_slope_ms_per_tok * k)
            ms_per_token = step_ms / exp_toks
            speedup = t_target_ms / ms_per_token
            entry = {
                "alpha": alpha,
                "k": k,
                "expected_tokens": round(exp_toks, 3),
                "step_ms": round(step_ms, 2),
                "ms_per_token": round(ms_per_token, 2),
                "speedup": round(speedup, 3),
            }
            grid.append(entry)
            if best_entry is None or entry["speedup"] > best_entry["speedup"]:
                best_entry = entry
        assert best_entry is not None
        best_by_alpha[f"alpha_{alpha}"] = best_entry

    # Verify key theoretical behaviors:
    # 1. At high alignment (alpha=0.85), k=4..8 gives strong speedup (>2.5x)
    # 2. At poor alignment (alpha=0.3) and excessive k=12, speculative decoding is SLOWER than baseline (<1.0x)
    slowdown_case = [r for r in grid if r["alpha"] == 0.3 and r["k"] == 12][0]
    aligned_case_k4 = [r for r in grid if r["alpha"] == 0.85 and r["k"] == 4][0]
    aligned_case_k8 = [r for r in grid if r["alpha"] == 0.85 and r["k"] == 8][0]

    assert slowdown_case["speedup"] < 1.0
    assert aligned_case_k4["speedup"] > 2.5
    assert aligned_case_k8["speedup"] > aligned_case_k4["speedup"]

    return {
        "lab_id": "lab06_speculative_decoding_verification",
        "slug": "06-speculative-decoding-and-draft-verification",
        "title": "Speculative Decoding: Draft Length, Acceptance Rate, and Speedup Envelope",
        "fundamental_limit": "feedback_or_delay",
        "status": "pass",
        "metrics": {
            "baseline_ms_per_token": t_target_ms,
            "alpha_0_85_k4_speedup": aligned_case_k4["speedup"],
            "alpha_0_85_k8_speedup": aligned_case_k8["speedup"],
            "alpha_0_90_best_speedup": best_by_alpha["alpha_0.9"]["speedup"],
            "alpha_0_90_best_k": best_by_alpha["alpha_0.9"]["k"],
            "alpha_0_30_k12_slowdown_factor": slowdown_case["speedup"],
        },
        "best_by_alpha": best_by_alpha,
        "grid": grid,
        "takeaway": (
            f"At alpha=0.85, drafting k=8 achieves {aligned_case_k8['speedup']}x speedup "
            f"({aligned_case_k8['expected_tokens']} tokens/step), whereas at poor alignment (alpha=0.30, k=12) "
            f"wasted drafts drop speed to {slowdown_case['speedup']}x (slower than baseline)."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
