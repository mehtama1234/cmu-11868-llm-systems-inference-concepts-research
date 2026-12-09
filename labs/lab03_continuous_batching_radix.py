#!/usr/bin/env python3
"""Lab 03: Continuous Batching & RadixAttention Prefix Tree with Cache-Aware Routing (Zero-GPU, pure stdlib)."""
from __future__ import annotations

import json
import random
from typing import Any


class _RadixNode:
    def __init__(self, tokens: tuple[int, ...] = ()) -> None:
        self.tokens = tokens
        self.children: dict[int, _RadixNode] = {}
        self.parent: _RadixNode | None = None
        self.last_used: int = 0


class _RadixCache:
    """Minimal pure-Python RadixAttention prefix tree with edge splitting and LRU leaf eviction."""

    def __init__(self, capacity_tokens: int) -> None:
        self.root = _RadixNode()
        self.capacity = capacity_tokens
        self.used = 0
        self.clock = 0

    def match_and_insert(self, seq: tuple[int, ...]) -> int:
        self.clock += 1
        node = self.root
        idx = 0
        matched = 0
        while idx < len(seq) and seq[idx] in node.children:
            child = node.children[seq[idx]]
            child.last_used = self.clock
            edge = child.tokens
            k = 0
            while k < len(edge) and idx + k < len(seq) and edge[k] == seq[idx + k]:
                k += 1
            matched += k
            idx += k
            if k < len(edge):
                # Split edge
                mid = _RadixNode(edge[:k])
                mid.parent = node
                mid.last_used = self.clock
                node.children[edge[0]] = mid
                child.tokens = edge[k:]
                child.parent = mid
                mid.children[child.tokens[0]] = child
                node = mid
                break
            node = child

        rem = seq[idx:]
        if rem:
            self._evict_for(len(rem))
            leaf = _RadixNode(rem)
            leaf.parent = node
            leaf.last_used = self.clock
            node.children[rem[0]] = leaf
            self.used += len(rem)
        return matched

    def _evict_for(self, needed: int) -> None:
        while self.used + needed > self.capacity:
            leaves: list[_RadixNode] = []
            stack = list(self.root.children.values())
            while stack:
                cur = stack.pop()
                if not cur.children:
                    leaves.append(cur)
                else:
                    stack.extend(cur.children.values())
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_used)
            assert victim.parent is not None
            del victim.parent.children[victim.tokens[0]]
            self.used -= len(victim.tokens)

    def predict_match(self, seq: tuple[int, ...]) -> int:
        node = self.root
        idx = 0
        matched = 0
        while idx < len(seq) and seq[idx] in node.children:
            child = node.children[seq[idx]]
            edge = child.tokens
            k = 0
            while k < len(edge) and idx + k < len(seq) and edge[k] == seq[idx + k]:
                k += 1
            matched += k
            idx += k
            if k < len(edge):
                break
            node = child
        return matched


def simulate() -> dict[str, Any]:
    rng = random.Random(11868)
    batch_slots = 8
    # 64 requests with high output-length variance (10..200 tokens, heavy tail)
    out_lengths = [rng.choice([12, 18, 25, 35, 50, 80, 140, 200]) for _ in range(64)]

    # 1. Static request-level batching
    static_iters = 0
    static_useful_slots = sum(out_lengths)
    for i in range(0, len(out_lengths), batch_slots):
        wave = out_lengths[i : i + batch_slots]
        static_iters += max(wave)
    static_util_pct = (static_useful_slots / (static_iters * batch_slots)) * 100.0

    # 2. Orca iteration-level continuous batching
    queue = list(out_lengths)
    active: list[int] = []
    cont_iters = 0
    while queue or active:
        while len(active) < batch_slots and queue:
            active.append(queue.pop(0))
        cont_iters += 1
        active = [rem - 1 for rem in active if rem > 1]
    cont_util_pct = (static_useful_slots / (cont_iters * batch_slots)) * 100.0

    # 3. Multi-replica RadixAttention: Round-Robin vs. Cache-Aware Routing (4 replicas, 4 shared system prefixes)
    num_replicas = 4
    prefixes = [tuple(range(p * 1000, p * 1000 + 256)) for p in range(num_replicas)]
    prompts = []
    for req_id in range(80):
        p_idx = req_id % num_replicas
        suffix = tuple(range(10000 + req_id * 64, 10000 + req_id * 64 + 64))
        prompts.append(prefixes[p_idx] + suffix)
    rng.shuffle(prompts)

    rr_caches = [_RadixCache(capacity_tokens=2048) for _ in range(num_replicas)]
    ca_caches = [_RadixCache(capacity_tokens=2048) for _ in range(num_replicas)]
    total_prompt_tokens = sum(len(p) for p in prompts)

    rr_hits = 0
    for i, prompt in enumerate(prompts):
        rr_hits += rr_caches[i % num_replicas].match_and_insert(prompt)

    ca_hits = 0
    ca_loads = [0] * num_replicas
    for prompt in prompts:
        # Pick replica with highest predicted prefix match (tie-break by lowest load)
        best_r = max(range(num_replicas), key=lambda r: (ca_caches[r].predict_match(prompt), -ca_loads[r]))
        ca_hits += ca_caches[best_r].match_and_insert(prompt)
        ca_loads[best_r] += 1

    rr_hit_rate_pct = (rr_hits / total_prompt_tokens) * 100.0
    ca_hit_rate_pct = (ca_hits / total_prompt_tokens) * 100.0

    return {
        "lab_id": "lab03_continuous_batching_radix",
        "topic": "03-continuous-batching-and-radixattention",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "static_batch_iters": static_iters,
            "continuous_batch_iters": cont_iters,
            "continuous_batch_speedup_x": round(static_iters / cont_iters, 2),
            "static_slot_util_pct": round(static_util_pct, 2),
            "continuous_slot_util_pct": round(cont_util_pct, 2),
            "round_robin_prefix_hit_pct": round(rr_hit_rate_pct, 2),
            "cache_aware_prefix_hit_pct": round(ca_hit_rate_pct, 2),
        },
        "takeaway": (
            f"Iteration-level continuous batching lifts GPU slot utilization from {static_util_pct:.1f}% to "
            f"{cont_util_pct:.1f}% ({static_iters / cont_iters:.2f}x fewer iterations), and cache-aware RadixAttention "
            f"routing raises prefix cache hit rate from {rr_hit_rate_pct:.1f}% to {ca_hit_rate_pct:.1f}%."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
