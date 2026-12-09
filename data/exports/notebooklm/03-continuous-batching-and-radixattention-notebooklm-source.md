# cmu-11868-llm-systems-inference-concepts-research — Why does one long answer stall everyone else in an AI server line?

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

---

# Why does one long answer stall everyone else in an AI server line?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** seat, turn, prefix, tree, wait

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do short user requests sit idle waiting for one long reply, and why do servers keep re-reading the same opening instructions?

Static batching locks every user in a group until the longest reply ends, leaving finished seats empty while new users wait outside. Checking seats after every single word turn lets finished replies leave immediately and new requests enter right away. Keeping finished opening notes in a shared prefix tree also skips re-reading repeated prompts, unless every user sends a brand-new unique prompt with identical reply length.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Orca replaces request-level batching with iteration-level continuous batching plus selective batching, and SGLang's RadixAttention retains finished KV blocks in a CPU radix tree with LRU leaf eviction, cache-aware scheduling, and overlapped CPU-GPU execution.
2. **Why it helps:** Evicting completed requests and admitting queued requests after every single token iteration eliminates straggler padding bubbles, while matching incoming prompts against the radix tree skips redundant prefill compute and KV writes for shared prefixes.
3. **Why that matters:** Serving workloads have wide output-length variance and heavy prefix overlap (multi-turn chat, coding agents, few-shot prompts), so eliminating idle straggler waiting and repeated prefix recomputation removes major wasted compute and queueing delay (36.9x throughput in Orca vs. FasterTransformer; 20% to 75% cache hit rate with cache-aware load balancing in SGLang).
4. **Simple picture:** A restaurant that seats new diners at each table the moment the previous party pays—instead of waiting for the slowest table in the entire dining room to finish dessert—while keeping pre-chopped house salad ready for repeat orders.
5. **What would disprove it:** Run a synthetic workload where every request generates the exact same number of output tokens and shares zero prompt prefix tokens; if continuous batching and RadixAttention still beat static batching in throughput or prefill time, the straggler-waiting and prefix-reuse explanation is wrong.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A photocopy shop that lets quick one-page jobs leave the counter immediately while keeping a laminated master copy of a popular tax form next to the copier so repeat customers do not need it re-scanned.
- **Where the analogy breaks:** In a copy shop, serving two customers at different steps is trivial; in a Transformer, mixing requests at different sequence lengths breaks standard batched attention, so the engine must selectively batch shared-weight linear layers while executing ragged or paged attention per request.
- **Boundary / counterexample:** When prompts share no common prefix (single-shot unrelated queries), RadixAttention's hit rate drops toward zero; additionally, aggressive longest-prefix-first reordering or cache-aware routing can starve unique-prefix requests or hot-spot one replica unless bounded by fairness and load balancing.
- **Transfer puzzle:** A cloud build farm compiles 500 pull requests per hour. Currently it groups 16 PRs into a fixed wave and waits for the slowest C++ build before starting the next wave, and wipes the dependency cache after every wave. *Predict the two gains from switching to per-job slot refilling plus a shared prefix-indexed dependency cache, and state when the prefix cache stops helping.*
  - *Strong answer:* Predicts slot refilling removes straggler idle bubbles while the prefix cache skips rebuilding shared base layers, and notes the cache stops helping when every PR uses a completely disjoint toolchain with no shared prefix.
  - *Common misconception:* Believes continuous refilling makes each individual C++ compilation run faster rather than eliminating waiting bubbles between jobs.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Iteration-Level Continuous Batching (Orca)** (swapping finished and waiting requests in and out of batch seats after every single token turn), **Selective Batching** (combining weight-heavy layers across mixed-length requests while running attention separately per request), **RadixAttention & LRU Leaf Eviction** (storing saved opening notes in a branching prefix tree and dropping the least-used leaves when memory fills), **Cache-Aware Load Balancing & Overlapped Scheduling** (sending prompts to the server that already holds their prefix while planning the next batch during GPU work)
- **Source:** `research/deep-surveys/03-continuous-batching-and-radixattention.md` (SHA-256: `2ffe3f65af3a067d…`)
- **What proof does not establish:** Does not prove that cache-aware reordering preserves strict tail-latency fairness for unique-prefix requests or that single-node HBM prefix caches avoid thrashing when concurrent active sessions exceed GPU memory.
