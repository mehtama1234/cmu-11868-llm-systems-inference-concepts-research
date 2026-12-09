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
