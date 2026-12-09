#!/usr/bin/env python3
"""Lab 01: GPU Memory Roofline & Exact Online-Softmax FlashAttention Verification (Zero-GPU, pure stdlib)."""
from __future__ import annotations

import json
import math
import random
from typing import Any


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _standard_attention(q: list[list[float]], k: list[list[float]], v: list[list[float]]) -> list[list[float]]:
    n = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out = [[0.0] * d for _ in range(n)]
    for i in range(n):
        scores = [_dot(q[i], k[j]) * scale for j in range(n)]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        for j in range(n):
            p = exps[j] / denom
            for c in range(d):
                out[i][c] += p * v[j][c]
    return out


def _tiled_flash_attention(
    q: list[list[float]], k: list[list[float]], v: list[list[float]], block_size: int = 8
) -> list[list[float]]:
    """Exact tiled attention with online softmax rescaling (Dao et al., 2022 Algorithm 1)."""
    n = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out = [[0.0] * d for _ in range(n)]
    row_m = [-float("inf")] * n
    row_l = [0.0] * n

    for j0 in range(0, n, block_size):
        j1 = min(n, j0 + block_size)
        for i0 in range(0, n, block_size):
            i1 = min(n, i0 + block_size)
            for i in range(i0, i1):
                tile_scores = [_dot(q[i], k[j]) * scale for j in range(j0, j1)]
                m_tile = max(tile_scores)
                m_old = row_m[i]
                m_new = max(m_old, m_tile)
                alpha = 0.0 if m_old == -float("inf") else math.exp(m_old - m_new)
                p_tile = [math.exp(s - m_new) for s in tile_scores]
                l_tile = sum(p_tile)
                l_new = alpha * row_l[i] + l_tile
                for c in range(d):
                    acc = alpha * row_l[i] * out[i][c]
                    for idx, j in enumerate(range(j0, j1)):
                        acc += p_tile[idx] * v[j][c]
                    out[i][c] = acc / l_new
                row_m[i] = m_new
                row_l[i] = l_new
    return out


def simulate() -> dict[str, Any]:
    # 1. Roofline verification (CMU 11-868 llmsys-04 p. 6-7: A100-80G PCIe)
    a100_bw_gb_s = 1935.0
    a100_fp32_peak_tflops = 19.5
    naive_ai = 2.0 / (2.0 * 4.0)  # 0.25 FLOP/B
    naive_gflops = a100_bw_gb_s * naive_ai  # 483.75 GFLOP/s
    naive_fp32_util_pct = (naive_gflops / (a100_fp32_peak_tflops * 1000.0)) * 100.0

    # H100 FP16/BF16 ridge point (llmsys-02 p. 15 / llmsys-04 p. 20)
    h100_fp16_tflops = 1979.0
    h100_bw_tb_s = 3.35
    h100_ridge_flop_per_byte = h100_fp16_tflops / h100_bw_tb_s

    # 2. Exact numerical verification of online-softmax tiled FlashAttention
    rng = random.Random(11868)
    n_test, d_test = 32, 16
    q = [[rng.uniform(-1.0, 1.0) for _ in range(d_test)] for _ in range(n_test)]
    k = [[rng.uniform(-1.0, 1.0) for _ in range(d_test)] for _ in range(n_test)]
    v = [[rng.uniform(-1.0, 1.0) for _ in range(d_test)] for _ in range(n_test)]
    ref = _standard_attention(q, k, v)
    flash = _tiled_flash_attention(q, k, v, block_size=8)
    max_abs_err = max(abs(ref[i][c] - flash[i][c]) for i in range(n_test) for c in range(d_test))

    # 3. Analytic HBM IO model at N=4096, d=128, FP16 (2 bytes), SRAM M=128KB (65536 FP16 elems)
    n_seq, d_head, elem_bytes = 4096, 128, 2
    sram_elems = 65536  # 128 KB usable SRAM tile budget
    # Standard forward HBM traffic: read Q,K (2Nd), write S (N^2), read S (N^2), write P (N^2), read P,V (N^2+Nd), write O (Nd)
    std_hbm_bytes = (4 * n_seq * d_head + 4 * n_seq * n_seq) * elem_bytes
    # FlashAttention forward HBM traffic: O(N^2 * d^2 / M) + Q,O read/write
    bc = max(1, sram_elems // (4 * d_head))
    tr = math.ceil(n_seq / bc)
    flash_hbm_bytes = (2 * n_seq * d_head + 2 * tr * n_seq * d_head) * elem_bytes
    hbm_io_reduction_x = std_hbm_bytes / flash_hbm_bytes
    std_attn_mem_mb = (n_seq * n_seq * elem_bytes) / (1024 * 1024)
    flash_lse_mem_mb = (n_seq * 4) / (1024 * 1024)

    return {
        "lab_id": "lab01_gpu_roofline_flashattention",
        "topic": "01-gpu-memory-roofline-and-flashattention",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "a100_naive_matmul_gflops": round(naive_gflops, 2),
            "a100_naive_fp32_util_pct": round(naive_fp32_util_pct, 2),
            "h100_fp16_ridge_flop_per_byte": round(h100_ridge_flop_per_byte, 1),
            "tiled_online_softmax_max_abs_err": float(f"{max_abs_err:.2e}"),
            "n4096_d128_hbm_io_reduction_x": round(hbm_io_reduction_x, 2),
            "n4096_attn_matrix_mb": round(std_attn_mem_mb, 2),
            "n4096_flash_stats_mb": round(flash_lse_mem_mb, 4),
        },
        "takeaway": (
            f"Naive A100 FP32 matmul hits only {naive_fp32_util_pct:.2f}% of peak FLOPs due to 0.25 FLOP/B HBM traffic; "
            f"tiled online-softmax FlashAttention matches exact attention to {max_abs_err:.1e} while cutting N=4096 HBM IO by {hbm_io_reduction_x:.2f}x."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
