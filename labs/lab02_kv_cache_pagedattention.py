#!/usr/bin/env python3
"""Lab 02: KV-Cache Contiguous Fragmentation vs. PagedAttention & Copy-on-Write Sharing (Zero-GPU, pure stdlib)."""
from __future__ import annotations

import json
import math
import random
from typing import Any


def simulate() -> dict[str, Any]:
    rng = random.Random(11868)
    # 13B-scale KV pool: 12 GB available KV cache, ~1 MB/token -> 12,288 token slots (llmsys-24 p. 11-12)
    total_kv_slots = 12288
    max_seq_len = 2048
    block_size = 16

    # Generate 64 realistic variable-length requests (prompt 128..512, actual output 32..384)
    requests = [(rng.randint(128, 512), rng.randint(32, 384)) for _ in range(64)]

    # 1. Contiguous pre-allocation: every admitted request reserves max_seq_len contiguous slots
    contig_admitted = 0
    contig_used_tokens = 0
    contig_reserved_slots = 0
    for prompt_len, out_len in requests:
        if contig_reserved_slots + max_seq_len <= total_kv_slots:
            contig_admitted += 1
            contig_reserved_slots += max_seq_len
            contig_used_tokens += prompt_len + out_len
        else:
            break
    contig_util_pct = (contig_used_tokens / total_kv_slots) * 100.0
    contig_waste_pct = 100.0 - contig_util_pct

    # 2. PagedAttention: allocate fixed 16-token blocks on demand
    total_phys_blocks = total_kv_slots // block_size
    paged_admitted = 0
    paged_used_tokens = 0
    paged_alloc_blocks = 0
    for prompt_len, out_len in requests:
        needed_blocks = math.ceil((prompt_len + out_len) / block_size)
        if paged_alloc_blocks + needed_blocks <= total_phys_blocks:
            paged_admitted += 1
            paged_alloc_blocks += needed_blocks
            paged_used_tokens += prompt_len + out_len
        else:
            break
    paged_alloc_slots = paged_alloc_blocks * block_size
    paged_util_pct = (paged_used_tokens / paged_alloc_slots) * 100.0
    paged_internal_frag_pct = ((paged_alloc_slots - paged_used_tokens) / paged_alloc_slots) * 100.0

    # 3. Copy-on-Write sharing for beam search (beam_width = 4, shared 512-token prompt, 128-token output/beam)
    beam_width = 4
    shared_prompt = 512
    beam_out = 128
    blocks_no_cow = beam_width * math.ceil((shared_prompt + beam_out) / block_size)
    # Prompt blocks shared once (all full prompt blocks shared), each beam allocates its own output blocks
    blocks_with_cow = math.ceil(shared_prompt / block_size) + beam_width * math.ceil(beam_out / block_size)
    cow_memory_saved_pct = ((blocks_no_cow - blocks_with_cow) / blocks_no_cow) * 100.0

    return {
        "lab_id": "lab02_kv_cache_pagedattention",
        "topic": "02-kv-cache-and-pagedattention-vllm",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "contiguous_max_batch": contig_admitted,
            "contiguous_kv_util_pct": round(contig_util_pct, 2),
            "contiguous_waste_pct": round(contig_waste_pct, 2),
            "paged_max_batch": paged_admitted,
            "paged_kv_util_pct": round(paged_util_pct, 2),
            "paged_internal_frag_pct": round(paged_internal_frag_pct, 2),
            "batch_capacity_multiplier_x": round(paged_admitted / contig_admitted, 2),
            "beam4_cow_blocks_saved_pct": round(cow_memory_saved_pct, 2),
        },
        "takeaway": (
            f"PagedAttention raises feasible batch size from {contig_admitted} to {paged_admitted} requests "
            f"({paged_admitted / contig_admitted:.2f}x) by cutting KV waste from {contig_waste_pct:.1f}% to "
            f"{paged_internal_frag_pct:.2f}%, and Copy-on-Write saves {cow_memory_saved_pct:.1f}% of blocks on beam-4 decoding."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
