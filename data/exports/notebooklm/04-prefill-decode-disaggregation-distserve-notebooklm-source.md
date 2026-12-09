# cmu-11868-llm-systems-inference-concepts-research — Why can a busy AI server finish many requests yet still feel slow to users?

# Deep Survey 04: Prefill-Decode Disaggregation & Goodput Optimization (DistServe)

> **Status:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`  
> **Fundamental Limit:** `feedback_or_delay`  
> **Pinned Local Sources:**
> - `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt` (Hao Zhang, SHA-256: `056c551585246038...`)
> - `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` (Vikram Sharma Mailthody, SHA-256: `1252b2cc96dadab0...`)
> - `raw-material/frontier-sources/03-distserve-osdi24.md` (Zhong et al., OSDI'24)
> - `raw-material/frontier-sources/05-nvidia-dynamo.md` (NVIDIA Dynamo)

---

## 1. High Throughput ≠ High Goodput Under Dual Phase SLOs

Interactive LLM applications enforce two distinct latency Service Level Objectives (SLOs) corresponding to the two phases of autoregressive generation (`llmsys-29`, p. 6, 31–34):
- **TTFT (Time to First Token):** Latency of the **prefill** phase (processing all input tokens in parallel to produce the initial KV cache and first token).
- **TPOT (Time Per Output Token):** Average latency between consecutive tokens during the **decode** phase (e.g., P99 = 250 ms for human-reading-speed chatbots vs. P99 = 35 ms for high-rate data/code output; `llmsys-29`, p. 31).

Raw **throughput** (total completed requests per second) ignores whether responses arrived on time. **Goodput** measures completed requests per second *that satisfy both TTFT and TPOT SLOs* (`llmsys-29`, p. 32–34). A system pushing 10 req/s of raw throughput can collapse to 3 req/s of goodput when phase interference pushes tail latencies over the SLO boundary.

---

## 2. Why Colocating Prefill and Decode Breaks SLOs

Prefill and decode have opposite hardware profiles (`llmsys-29`, p. 10, 36):
- **Prefill is compute-bound:** Processing a prompt of length $N$ executes large matrix-matrix multiplications (GEMMs); even a single prompt saturates GPU Tensor Cores.
- **Decode is memory-bandwidth-bound:** Generating 1 token per request degenerates GEMM into matrix-vector multiplication (GEMV), requiring large batch sizes to saturate compute.

Colocating both phases on the same GPU via continuous batching creates two structural penalties (`llmsys-29`, p. 37–42):
1. **Prefill-Decode Interference:** Injecting a new prefill into a running decode batch stalls every active decode request for the entire prefill duration, causing severe TPOT spikes. Conversely, holding a prefill behind running decodes spikes TTFT (`llmsys-29`, p. 37–38).
2. **Coupled Parallelism & Over-Provisioning:** Both phases are forced to share one GPU count and parallelism plan (TP/PP/DP). Satisfying the stricter SLO forces over-provisioning GPUs (e.g., 4× GPU cost) even when the other phase is underutilized (`llmsys-29`, p. 39–40).

---

## 3. DistServe: Disaggregated Instances & Bandwidth-Aware Placement

DistServe (Zhong et al., OSDI'24; `llmsys-29`, p. 43–62; `03-distserve-osdi24.md`) assigns prefill and decode to **separate GPU instances** (`x` prefill instances and `y` decode instances, `xPyD`), each holding its own copy of model weights:

1. **Elimination of Cross-Phase Interference:** Prefill instances optimize purely for TTFT; decode instances optimize purely for TPOT without ever being paused by incoming prompts (`llmsys-29`, p. 44).
2. **Decoupled Parallelism:** Each pool selects its optimal Tensor/Pipeline/Data/Expert Parallelism independently. For example, a 2P1D configuration can achieve **2× per-GPU goodput** over colocation (`llmsys-29`, p. 46–47), and DeepSeek-V3 pairs `4 TP/SP + 8 DP + 32 EP` on prefill with `4 TP/SP + DP80 + EP320` on decode (`llmsys-29`, p. 66).
3. **Bandwidth-Aware Placement (`llmsys-29`, p. 50–55):**
   - **High-bandwidth clusters (InfiniBand):** Optimize prefill and decode parallelism independently via simulation and scale out by replication.
   - **Low-bandwidth clusters (intra-node NVLink):** Because KV-cache transfer occurs strictly between matching layers, DistServe co-locates the same pipeline stages of prefill and decode instances on the same node so KV migration stays on high-speed NVLink. On a 175B model on A100 GPUs, even PCIe KV transfer latency is smaller than one decode step (`llmsys-29`, p. 55).

### Verified Empirical Results
- **DistServe OSDI'24 (`03-distserve-osdi24.md`, arXiv:2401.09670):** Serves up to **7.4× more requests** or **12.6× tighter SLOs** while keeping **>90% of requests** within latency constraints.
- **CMU 11-868 Lecture 29 (`llmsys-29`, p. 56):** Achieves **2.0×–4.48×** higher per-GPU goodput vs. vanilla vLLM (Chatbot: **2.0–3.4×**, Code Completion: **3.2×**, Summarization: **4.5×**).
- **Datacenter Orchestration (NVIDIA Dynamo, `05-nvidia-dynamo.md`, `llmsys-26`, p. 3):** Productionizes disaggregation with a **KV-cache-aware Smart Router**, dynamic **Planner** (rebalancing `xPyD` ratios under shifting traffic), and **NIXL** asynchronous KV transfer library.

---

## 4. Evidence Boundaries & Disproof Conditions

- **Weight Duplication & Minimum Cluster Size:** Disaggregation requires at least two separate model replicas (one prefill, one decode). On 1–2 GPUs or very low traffic, duplicating weights and paying KV-transfer overhead can reduce net goodput compared to colocation with chunked prefill.
- **Workload Shift Risk:** Static `xPyD` ratios underutilize one pool if traffic shifts abruptly between long-prompt summarization (prefill-heavy) and long-output reasoning (decode-heavy) without dynamic pool rebalancing.
- **Disproof Condition:** If prompts were very short (so prefill took less time than a single decode step) or if inter-GPU network bandwidth were too slow to transfer KV caches within the TTFT/TPOT budget, disaggregating prefill and decode would add transfer delay without eliminating meaningful interference.

---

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
