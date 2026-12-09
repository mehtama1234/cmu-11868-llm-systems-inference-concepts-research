# NVIDIA Dynamo and SLO Goodput Economics — Clean Companion Writeup

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research` · **Fundamental Limit:** `incentive_or_proxy_gap` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can a busy factory ship more total boxes per hour yet lose money because too many deliveries arrive late?

Tracking only the raw count of finished orders hides how many arrived too late to keep a customer promise. When heavy setup jobs share the same machines as steady delivery jobs, the delays pile up and ruin the real cost per on-time order. A smart serving fleet must split those two kinds of work and scale each pool to protect the latency promise.

## 2. 5-Rung Why-Ladder
1. **What changed:** NVIDIA Dynamo replaces raw-throughput co-located serving with an SLA-driven disaggregated control plane combining separate Prefill and Decode GPU pools, KV-aware routing, an online ARIMA/Prophet Planner, offline AIConfigurator, and tiered NIXL KV transfer.
2. **Why it helps:** Separating compute-bound prefill from memory-bandwidth-bound decode removes cross-phase interference and lets each pool run its own parallelism and replica count, while KV-aware routing sends requests to workers that already hold matching prefix caches.
3. **Why that matters:** Optimizing raw throughput as a proxy for serving cost breaks down whenever large batches violate TTFT or TPOT deadlines; measuring and scheduling directly for SLO goodput aligns GPU spend with billable on-time requests.
4. **Simple picture:** A restaurant separates bulk catering prep from the fast lunch counter so a 200-box catering order never makes walk-in diners wait 40 minutes for a sandwich and walk out unpaid.
5. **What would disprove it:** If all requests have no latency deadline (such as offline batch post-training) or if prompts are so short that prefill never stalls decode, co-located serving matches or beats disaggregated serving on $/M tokens without incurring KV transfer overhead.

## 3. Analogy & Where It Breaks
- **Familiar example:** A delivery hub pays drivers strictly by total parcels delivered per shift, so drivers cram vans full and start late—raising total parcels per hour while missing guaranteed 2-hour delivery windows.
- **Where it breaks:** Delivery vans carry independent parcels, whereas LLM prefill produces large KV cache tensors that must be moved over high-bandwidth interconnects (such as NIXL/RDMA) to the decode worker before the first token streams.

## 4. Active-Recall Transfer Check
- **Scenario:** A cloud API team celebrates doubling its cluster's tokens-per-second benchmark by increasing max batch size on co-located GPUs, but customer churn rises because interactive IDE autocomplete users now see 900 ms first-token stalls whenever long document summaries enter the batch.
- **Question:** *Why did the team's headline metric improve while product revenue fell, and what architectural and metric change fixes it?*
- **Strong answer:** Identifies the proxy gap between raw throughput and SLO goodput: co-located long prefills caused TTFT/TPOT violations that invalidated interactive requests; switching optimization to SLO goodput ($/good request) and disaggregating prefill from decode restores on-time delivery.
- **Common misconception:** Assumes higher GPU utilization and higher tokens/sec automatically mean lower serving cost per useful customer request.
