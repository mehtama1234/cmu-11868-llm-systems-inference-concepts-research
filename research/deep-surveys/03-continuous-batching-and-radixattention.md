# Deep Survey 03: Continuous Batching, Prefix Sharing & RadixAttention

> **Status:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`  
> **Fundamental Limit:** `waiting_or_movement`  
> **Pinned Local Sources:**
> - `raw-material/auto-ingested/osdi22-yu.txt` (Orca, Yu et al., OSDI'22, SHA-256: `b17d631202a9eb63...`)
> - `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (Lei Li, SHA-256: `73d5b43aa19bb09b...`)
> - `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt` (Hao Zhang, p. 15–28, SHA-256: `056c551585246038...`)
> - `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md` (Zheng et al., NeurIPS'24)

---

## 1. Two Sources of Wasted Waiting and Redundant Work in LLM Serving

Production LLM servers handle tens of thousands of concurrent requests per second (e.g., 200M DAU, 2.5B prompts/day, 30k req/s; `llmsys-22`, p. 3) across multi-turn chat, few-shot in-context prompts, and multi-generation sampling (`llmsys-22`, p. 4–6). Naive serving suffers from two compounding forms of waiting and redundant data movement:

1. **Request-Level Batch Stalls (Straggler Waiting):** Under static request-level batching (e.g., Triton + FasterTransformer), a batch of requests runs until the *longest* generation finishes. Early-finishing requests cannot return to clients and occupy idle GPU slots, while newly arrived requests wait in the queue until the entire batch drains (`osdi22-yu.txt`, p. 2–3; `llmsys-22`, p. 13; `llmsys-29`, p. 15).
2. **Redundant Prefix Recomputation:** In multi-turn chat, coding agents, and shared-document QA, consecutive requests share long identical prefixes (system prompts, tool schemas, prior turns). Discarding KV caches when a request finishes forces the server to re-run prefill over the same prefix tokens repeatedly (`llmsys-22`, p. 5–6, 21).

---

## 2. Iteration-Level Continuous Batching & Selective Batching (Orca)

Orca (Yu et al., OSDI'22; `osdi22-yu.txt`, p. 2–3; `llmsys-22`, p. 14–15) resolves request-level waiting with two coupled mechanisms:

1. **Iteration-Level Scheduling:** Instead of scheduling at the granularity of a complete request, the scheduler invokes the execution engine for **one token generation iteration** at a time. Finished requests exit immediately after their `<EOS>` iteration and newly arrived requests join the active batch on the very next iteration (`osdi22-yu.txt`, p. 3; `llmsys-29`, p. 16–27).
2. **Selective Batching:** Mixing requests at different sequence positions (or mixing prefill and decode) produces variable-length attention tensors that cannot be naively stacked. Orca splits the batch for the parameter-free Attention operator—running each request's attention individually (or via paged/ragged kernels)—while batching all parameter-heavy linear, LayerNorm, and GeLU operations so model weights are read once from HBM and reused across the whole batch (`osdi22-yu.txt`, p. 3; `llmsys-22`, p. 15).

### Verified Impact
- **Orca (OSDI'22, `osdi22-yu.txt`, p. 2–3):** On GPT-3 175B, iteration-level scheduling + selective batching delivers **36.9× higher throughput** at the same latency compared to NVIDIA FasterTransformer.
- **Lecture 29 (`llmsys-29`, p. 28):** Continuous batching typically improves throughput by **~10×** over static batching by eliminating straggler bubbles and queueing delays.

---

## 3. Automatic Prefix Reuse: RadixAttention & Cache-Aware Scheduling (SGLang)

Even with continuous batching, discarding KV blocks after a request exits wastes prefill compute on repeated prefixes. SGLang's **RadixAttention** (Zheng et al., NeurIPS'24; `llmsys-22`, p. 21–38; `02-sglang-radixattention-neurips24.md`) turns the KV cache into a persistent, automatically shared prefix cache:

1. **CPU-Managed Radix Tree:** KV-cache memory pointers are indexed in a compressed prefix trie (radix tree) on the CPU. Each edge stores a variable-length token sequence, and each node points to the corresponding paged KV blocks in GPU HBM (`llmsys-22`, p. 21–24).
2. **Longest-Prefix Match & Dynamic Node Split:** When a new prompt arrives, the scheduler traverses the radix tree to find the longest cached prefix, increments reference counts to pin those KV blocks, and runs prefill only for the unmatched suffix. Diverging suffixes split an existing edge cleanly (`llmsys-22`, p. 21, 27).
3. **LRU Leaf Eviction:** Finished requests release their references without immediately freeing GPU KV blocks (`llmsys-22`, p. 16). Only when GPU KV memory overflows are unreferenced leaf nodes evicted in Least Recently Used (LRU) order (`llmsys-22`, p. 28, 31–32).
4. **Cache-Aware Scheduling & Load Balancing:**
   - **Single-node reordering:** Waiting requests are sorted by matched prefix length to maximize the KV cache hit rate ($\text{\#cached tokens} / \text{\#total prompt tokens}$) before useful prefixes are evicted (`llmsys-22`, p. 35).
   - **Multi-replica cache-aware routing:** Instead of round-robin routing (which scatters identical prefixes across replicas and forces redundant prefills), a cache-aware load balancer routes each request to the worker holding the highest predicted prefix match. In CMU 11-868 Lecture 22 (`llmsys-22`, p. 38), cache-aware routing raised cache hit rate from **20% to 75%** and throughput from **82,665 to 158,596 tokens/s** (+91.9%).
5. **Zero-Overhead Overlapped Scheduler:** By overlapping CPU scheduling (radix-tree lookup, reordering, memory allocation) with GPU model execution via CUDA streams/events and delaying stop-condition checks by one iteration, SGLang eliminates CPU blocking stalls, achieving a **1.3× speedup** over a blocking OSS baseline (`llmsys-22`, p. 41–43).

---

## 4. Evidence Boundaries & Disproof Conditions

- **Workload Dependence of RadixAttention:** Prefix caching delivers large gains only when requests share significant token prefixes (multi-turn chat, tool-calling agents, few-shot prompts, shared-document RAG). On single-shot, completely distinct prompts with zero shared prefix, cache hit rate approaches 0% and RadixAttention reduces to standard continuous batching plus tree maintenance overhead.
- **Fairness vs. Hit-Rate Trade-off:** Pure longest-prefix-first scheduling can starve unique-prefix requests under heavy load unless paired with starvation guards; similarly, pure cache-affinity routing can overload a single replica serving a viral system prompt unless balanced against live queue depth.
- **Disproof Condition:** If all requests in a batch generated the exact same number of tokens with zero shared prefixes, static batching and continuous batching would have identical slot utilization, and RadixAttention would yield 0% prefill savings.
