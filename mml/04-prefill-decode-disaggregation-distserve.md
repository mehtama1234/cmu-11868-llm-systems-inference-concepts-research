# Why can a busy AI server finish many requests yet still feel slow to users?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** reader, writer, pause, deadline, lane

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can an AI server hit high total output per second while users still suffer long freezes before the first word or choppy pauses between words?

Reading a long prompt is heavy math work, while writing one word at a time is quick memory work with a tight deadline. Putting both jobs on the same chip makes every incoming reader pause all active writers, ruining user deadlines even when total output looks high. Splitting readers and writers into separate lanes removes those pauses, unless prompts are tiny or sending notes between lanes is too slow.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** DistServe (and datacenter orchestrators like NVIDIA Dynamo) disaggregates prefill and decode onto separate GPU instances with independent parallelism plans (xPyD), transferring the initial KV cache layer-by-layer over NVLink or InfiniBand.
2. **Why it helps:** Separating compute-bound prefill from memory-bandwidth-bound decode eliminates bidirectional batch interference (new prefills no longer stall active decode steps and ongoing decodes no longer delay prefills) and lets each pool choose its own parallelism strategy to meet TTFT and TPOT independently.
3. **Why that matters:** Interactive serving is governed by dual phase-specific latency deadlines (goodput = requests/s meeting both TTFT and TPOT SLOs); eliminating cross-phase delay spikes and coupled over-provisioning delivers 2.0-4.48x per-GPU goodput over colocated vLLM without buying extra GPUs solely to absorb interference.
4. **Simple picture:** Separating an airport security checkpoint into a heavy-luggage screening lane and an express carry-on lane so one traveler with five suitcases never freezes the line of express passengers.
5. **What would disprove it:** Serve a workload of very short prompts (where prefill takes less time than one decode step) or connect prefill and decode GPUs over a slow link where KV transfer exceeds the TTFT/TPOT budget; if disaggregation still beats colocation in per-GPU goodput there, the interference-delay explanation is wrong.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A busy restaurant kitchen that puts bulk morning prep on one line and fast plate-to-table grilling on a second line so a sudden 50-pound onion delivery never stalls orders already on the grill.
- **Where the analogy breaks:** In a kitchen, passing a bowl of chopped onions across the counter costs almost nothing; in disaggregated LLM serving, each pool must hold its own full copy of model weights in HBM and transfer gigabytes of KV cache across NVLink or InfiniBand before decode can begin.
- **Boundary / counterexample:** Disaggregation requires duplicating model weights across at least two replicas and paying KV-transfer latency; on 1-2 GPUs, lightly loaded short-prompt workloads, or slow interconnects, colocation with chunked prefill can beat disaggregation, and static xPyD ratios strand GPUs when prompt-to-output length ratios shift sharply.
- **Transfer puzzle:** A live database server handles both 2-millisecond point-lookup checkout queries and 400-millisecond full-table analytics scans on the same CPU cores. Total queries per second look high, yet 40% of checkout customers time out whenever an analytics scan starts. *Predict what happens to checkout deadline attainment when analytics scans and point lookups are split onto separate read replicas with fast replication, and name the condition where splitting fails.*
  - *Strong answer:* Predicts checkout goodput rises sharply because long scans no longer stall 2 ms lookups and each tier can tune its own hardware, while noting splitting fails if replication lag exceeds freshness deadlines or if total traffic is too tiny to justify duplicating storage.
  - *Common misconception:* Assumes splitting the servers increases total raw CPU compute rather than isolating tail-latency interference.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **TTFT, TPOT & Goodput** (first-word deadline, between-word deadline, and the rate of requests meeting both deadlines), **Prefill-Decode Interference** (a heavy prompt reader freezing active word writers when both share one chip), **Prefill-Decode Disaggregation (DistServe xPyD)** (splitting prompt reading and word writing into separate GPU lanes with tailored parallelism), **Bandwidth-Aware Placement & NIXL KV Transfer** (placing matching model layers on fast links so notes move between lanes faster than one writing step)
- **Source:** `research/deep-surveys/04-prefill-decode-disaggregation-distserve.md` (SHA-256: `a8d77141f64afa26…`)
- **What proof does not establish:** Does not prove that disaggregation increases raw throughput on small single-node clusters or that static xPyD ratios remain optimal under rapidly shifting prompt-to-output traffic distributions without dynamic autoscaling.
