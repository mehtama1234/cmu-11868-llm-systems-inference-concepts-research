# Frontier Source: SGLang & RadixAttention (NeurIPS 2024)

- **Primary URL:** https://arxiv.org/abs/2312.07104 (DOI: 10.48550/arXiv.2312.07104)
- **Code Repository:** https://github.com/sgl-project/sglang
- **Authors:** Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng
- **Venue / Date:** NeurIPS 2024 (arXiv submitted December 12, 2023)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (CMU 11-868 Lecture 22 by Lei Li, 47 slides)
- **Inspection Scope:** `selected_sections_read` (arXiv metadata & verified summaries + complete local CMU 11-868 Lecture 22 slides)

## Verified Core Findings & Design
1. **Automatic Prefix Reuse with RadixAttention:** Rather than discarding a request's KV cache upon completion, SGLang retains KV-cache pointers in a **radix tree** (compressed prefix trie) maintained on the CPU (`llmsys-22`, p. 21–24). Each edge represents a variable-length token sequence and each node points to the corresponding paged KV blocks in GPU memory.
2. **Longest-Prefix Lookup & LRU Eviction:** When a new prompt arrives, the scheduler traverses the radix tree to find the longest cached prefix, increments reference counts to pin active nodes, and computes prefill only for the uncached suffix. Under GPU memory pressure, unreferenced leaf nodes are evicted in Least Recently Used (LRU) order (`llmsys-22`, p. 28, 31–32).
3. **Cache-Aware Scheduling & Load Balancing:**
   - **Single-node:** Queued waiting requests are reordered by matched prefix length to maximize KV cache hit rate (`#cached_tokens / #total_prompt_tokens`) before eviction (`llmsys-22`, p. 35).
   - **Multi-replica:** A cache-aware load balancer tracks prefix residency across workers and routes requests to replicas with the highest predicted prefix match. In CMU 11-868 Lecture 22 (`llmsys-22`, p. 38), replacing round-robin with cache-aware routing raised cache hit rate from **20% to 75%** and throughput from **82,665 to 158,596 tokens/s**.
4. **Zero-Overhead Overlapped Scheduler:** By overlapping CPU scheduling (radix tree lookup, batch assembly, memory allocation) with GPU model worker execution and delaying stop-condition checks by one step using CUDA streams/events, SGLang hides CPU scheduling latency, achieving **1.3× speedup** over a blocking OSS baseline (`llmsys-22`, p. 41–43).
5. **Structured Programs & First-Class Constrained Decoding:** SGLang pairs RadixAttention with a frontend DSL for multi-call LLM programs (branching, tool use, few-shot prompts, multi-turn chat) and compiled grammar-guided decoding (e.g., XGrammar, `llmsys-22`, p. 45), reporting up to **6.4× higher throughput** on multi-call structured workloads (arXiv:2312.07104).

## Evidence Boundaries
- RadixAttention speedups depend directly on prefix overlap across requests (high in multi-turn chat, coding/tool agents, and shared-document RAG; near-zero on single-shot unrelated prompts).
- Cache-aware request reordering can introduce fairness or tail-latency skew (starvation) for requests with unique prefixes unless bounded by an aging or priority policy.
