# cmu-11868-llm-systems-inference-concepts-research — NVIDIA Dynamo and SLO Goodput Economics

# Deep Survey 08: NVIDIA Dynamo and SLO Goodput Economics

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `08-nvidia-dynamo-and-slo-goodput-economics`  
> **Fundamental Limit:** `incentive_or_proxy_gap`  
> **Verification Lab:** `labs/lab08_dynamo_slo_goodput_economics.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (NVIDIA Dynamo, Goodput, Disaggregated Serving, KV-Aware Routing, Planner) | `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` | `1252b2cc96dadab0430db0b19d6c1ebbf6c96b987c6d12da75be13204c9f048e` | `complete_source_read` (Pages 1–46 of 46) |
| Primary (LLM Serving Frameworks & App Stack Context) | `raw-material/auto-ingested/llmsys-30-serving-c4a70ab21cde01fb60068a256c6e163a.txt` | `05acbb11f0ad31c0d6a4347f5b603445633dd168e29c1d9ec5e87ed62f007605` | `complete_source_read` (Pages 1–49 of 49) |

## 2. Executive Thesis

Production LLM serving suffers from a classic **`incentive_or_proxy_gap`**: engineering teams and naive benchmarks frequently optimize **raw throughput** (`# requests/sec` or total `tokens/sec`) as a proxy for serving cost (`$/request`), yet real interactive applications (chat, code autocompletion, multi-turn agents) derive revenue only from requests that satisfy strict **Service Level Objectives (SLOs)** on both **Time To First Token (TTFT)** and **Time Per Output Token (TPOT)** (`llmsys-26-dynamo`, Pages 25–28, 31). When a co-located serving engine pushes batch sizes higher to maximize raw throughput, heavy compute-bound prefills stall memory-bound decodes, causing tail TTFT/TPOT violations so that **goodput** (`# requests/sec satisfying the SLO constraint`, Page 27) collapses even as raw throughput looks high.

**NVIDIA Dynamo** (`llmsys-26-dynamo`, Pages 32–43) treats datacenter-scale inference as an **AI factory Total Cost of Ownership (TCO) and goodput optimization problem** rather than a single-node engine problem. It combines **Prefill/Decode (P/D) disaggregation**, **KV-aware routing**, an **online SLA-driven Planner** + **offline AIConfigurator**, **multi-tier memory offloading** (`G1` HBM → `G2` Host DRAM → `G3` Local SSD → `G4` Network storage), **NIXL** cross-node transfer primitives, and **Grove** topology-aware Kubernetes orchestration—while supporting vLLM, SGLang, and TensorRT-LLM backends (`Pages 32, 45`).

## 3. First-Principles Mechanism & Architecture

### 3.1 Throughput vs. Goodput and the Pareto Frontier (`llmsys-26-dynamo`, Pages 25–31)
- **Proxy Metric Failure (Pages 26–27):**
  - `Throughput = # Requests / sec` ≈ proxy for `$/request`.
  - `Goodput = # Requests / sec satisfying the SLO constraint (TTFT & TPOT)` ≈ true `$/good request`.
- **Workload Divergence (Pages 28, 30–31):** Different workloads sit at opposite ends of the throughput–latency Pareto curve—for example, post-training favors high throughput, whereas code autocompletion requires low latency (`Page 28`). Meanwhile, production traffic mixes varying Input Sequence Lengths (ISLs, up to `1M+` tokens for RAG/code) and Output Sequence Lengths (OSLs, reasoning/agentic workflows) under fixed datacenter power (`>150 MW` at 100K-GPU scale, Pages 5, 9) and hardware budgets.

### 3.2 Why Co-Located Serving Breaks SLOs (`llmsys-26-dynamo`, Pages 17, 22, 34–35)
- **Phase Asymmetry:** Prefill is a **compute-bound** matrix-matrix multiplication (`GEMM`), whereas KV-cached decode is a **memory-bandwidth-bound** matrix-vector multiplication (`GEMV`, Pages 17, 22, 34).
- **Two Structural Coupling Failures (Page 35, citing DistServe / Splitwise):**
  1. **Prefill–Decode Interference:** Co-locating a long prefill with active decode batches spikes TPOT for every decoding user sharing that GPU.
  2. **Resource & Parallelism Coupling:** Co-located replicas force prefill and decode to use the exact same GPU count and parallelism degree, even though prefill and decode have different optimal TP/PP/batch configurations.

### 3.3 NVIDIA Dynamo's Modular Control & Data Plane (`llmsys-26-dynamo`, Pages 32–43)
1. **Disaggregated Serving (Pages 34–36):** Scales Prefill and Decode pools independently on separate GPUs with tailored parallelism strategies, transferring KV caches between them.
2. **KV-Aware Routing (Page 37):** Instead of round-robin or load-only routing, the router tracks per-worker KV cache metadata and load, directing requests to workers that already hold matching prefix blocks (e.g., system prompts or multi-turn history).
3. **Online Planner & Offline AIConfigurator (Pages 38–39):**
   - **Planner:** Collects live TTFT/ITL metrics, forecasts demand with ARIMA/Prophet load predictors, and autoscales Prefill and Decode replicas independently using an interpolator over profiler data to hold SLAs.
   - **AIConfigurator:** Offline CLI (`--model`, `--total_gpus`, `--system`, `--isl`, `--osl`, `--ttft`, `--tpot`) searches for the optimal disaggregated deployment configuration in `<1 min` on a laptop vs. `2 days` of empirical GPU sweeps, emitting ready-to-deploy Dynamo YAML (`Page 39`).
4. **Tiered KV Memory Management & NIXL (Pages 40–41):** Spills and reloads KV blocks across `G1` (HBM), `G2` (Host memory), `G3` (Local SSD), and `G4` (Network storage). **NIXL** provides a unified cross-node, cross-memory buffer-list transfer API abstracting UCX, GPUDirect Storage (GDS), Mooncake, POSIX, and 3FS backends (`Page 41`).
5. **Grove Orchestration & Fault Tolerance (Pages 42–43):** Topology-optimized Kubernetes scheduling (`PodClique`, `ScalingGroup` for Prefill and Decode) paired with request cancellation, high-availability router state, and token-level request migration on worker failure.
6. **Evolution from Single-Node Serving Stacks (`llmsys-30-serving`, Pages 20–36):** Traditional serving frameworks (NVIDIA Triton + TensorRT-LLM dynamic batching, HuggingFace TGI with FlashAttention/PagedAttention, LightLLM asynchronous tokenization + Token Attention) optimize single-replica GPU utilization; Dynamo layers fleet-wide disaggregation, KV-aware routing, and SLA-aware autoscaling above them.

## 4. Verified Quantitative Evidence (From Local Sources)

| System / Benchmark | Verified Metric | Exact Slide Citation |
| --- | --- | --- |
| AI compute growth | `4.2×` FLOPs growth per year for LLM models (Epoch AI); power is primary limiter beyond 2030 | `llmsys-26-dynamo`, Pages 8–9 |
| KV-Aware Routing (Baseten, Qwen3-480B) | `2×` faster TTFT, `1.5×` faster TPOT, `1.6×` higher TPS (routing raises KV hit rates across workers, e.g. `20% / 50% / 90%`) | `llmsys-26-dynamo`, Page 37 |
| Dynamo Planner (Alibaba ACK, APSARA 2025) | `80%` reduction in TTFT with `5%` fewer GPUs | `llmsys-26-dynamo`, Page 38 |
| AIConfigurator search time | `<1 min` on a laptop vs `2 days` using GPUs to find optimal disaggregated SLA config | `llmsys-26-dynamo`, Page 39 |
| Disaggregated serving + KV offloading | `2.2×` faster TTFT across multi-turn, codegen, and agent workloads | `llmsys-26-dynamo`, Page 40 |

## 5. Failure Modes & Operational Boundaries

1. **Raw Throughput Mirage (`incentive_or_proxy_gap`):** Maximizing total tokens/sec without gating on per-request TTFT and TPOT SLOs produces high nominal utilization while silently failing user-facing latency targets—raising the true `$/good request` dramatically.
2. **Static P/D Split Under Workload Drift:** Disaggregating prefill and decode with a fixed GPU ratio fails when traffic shifts from long-input RAG (prefill-heavy) to long-reasoning chain-of-thought (decode-heavy); without an online Planner (`Page 38`), one pool saturates while the other idles.
3. **KV Transfer Overhead on Short Prompts:** When input sequences are very short and KV cache reuse is negligible, disaggregating prefill and decode adds inter-node KV transfer latency with minimal interference reduction.
4. **Control-Plane & Routing Hotspots:** Naive KV-aware routing that sends every request to the single worker with the highest prefix match can overload that worker's queue unless routing jointly weighs KV hit rate and worker load (`Page 37`).

## 6. Verification Lab Link

`labs/lab08_dynamo_slo_goodput_economics.py` deterministically compares co-located vs. disaggregated serving across increasing arrival rates under strict TTFT and TPOT SLOs, exposing the exact regime where co-located raw throughput continues rising while **SLO goodput** collapses and effective `$/M good tokens` spikes.

---

# NVIDIA Dynamo and SLO Goodput Economics

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** count, late, split, promise, cost

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a busy factory ship more total boxes per hour yet lose money because too many deliveries arrive late?

Tracking only the raw count of finished orders hides how many arrived too late to keep a customer promise. When heavy setup jobs share the same machines as steady delivery jobs, the delays pile up and ruin the real cost per on-time order. A smart serving fleet must split those two kinds of work and scale each pool to protect the latency promise.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** NVIDIA Dynamo replaces raw-throughput co-located serving with an SLA-driven disaggregated control plane combining separate Prefill and Decode GPU pools, KV-aware routing, an online ARIMA/Prophet Planner, offline AIConfigurator, and tiered NIXL KV transfer.
2. **Why it helps:** Separating compute-bound prefill from memory-bandwidth-bound decode removes cross-phase interference and lets each pool run its own parallelism and replica count, while KV-aware routing sends requests to workers that already hold matching prefix caches.
3. **Why that matters:** Optimizing raw throughput as a proxy for serving cost breaks down whenever large batches violate TTFT or TPOT deadlines; measuring and scheduling directly for SLO goodput aligns GPU spend with billable on-time requests.
4. **Simple picture:** A restaurant separates bulk catering prep from the fast lunch counter so a 200-box catering order never makes walk-in diners wait 40 minutes for a sandwich and walk out unpaid.
5. **What would disprove it:** If all requests have no latency deadline (such as offline batch post-training) or if prompts are so short that prefill never stalls decode, co-located serving matches or beats disaggregated serving on $/M tokens without incurring KV transfer overhead.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A delivery hub pays drivers strictly by total parcels delivered per shift, so drivers cram vans full and start late—raising total parcels per hour while missing guaranteed 2-hour delivery windows.
- **Where the analogy breaks:** Delivery vans carry independent parcels, whereas LLM prefill produces large KV cache tensors that must be moved over high-bandwidth interconnects (such as NIXL/RDMA) to the decode worker before the first token streams.
- **Boundary / counterexample:** When workloads are latency-insensitive offline batch jobs (where raw throughput equals goodput) or when traffic shifts faster than autoscaling reacts on static P/D splits, disaggregation overhead can outweigh interference savings.
- **Transfer puzzle:** A cloud API team celebrates doubling its cluster's tokens-per-second benchmark by increasing max batch size on co-located GPUs, but customer churn rises because interactive IDE autocomplete users now see 900 ms first-token stalls whenever long document summaries enter the batch. *Why did the team's headline metric improve while product revenue fell, and what architectural and metric change fixes it?*
  - *Strong answer:* Identifies the proxy gap between raw throughput and SLO goodput: co-located long prefills caused TTFT/TPOT violations that invalidated interactive requests; switching optimization to SLO goodput ($/good request) and disaggregating prefill from decode restores on-time delivery.
  - *Common misconception:* Assumes higher GPU utilization and higher tokens/sec automatically mean lower serving cost per useful customer request.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Goodput (SLO-Compliant Throughput)** (count of requests per second that actually keep both latency promises), **TTFT & TPOT Service Level Objectives (SLOs)** (strict time promises for the first word and for the steady pace of each following word), **Prefill/Decode Disaggregation (NVIDIA Dynamo)** (splitting heavy prompt reading and steady word generation onto separate GPU pools), **KV-Aware Routing & Online Planner** (sending requests to workers that already hold matching notes while resizing pools as traffic shifts)
- **Source:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` (SHA-256: `1252b2cc96dadab0…`)
- **What proof does not establish:** Slide case studies (Baseten 2x TTFT / 1.5x TPOT / 1.6x TPS on Qwen3-480B; Alibaba ACK 80% TTFT reduction with 5% fewer GPUs; 2.2x TTFT with KV offloading) reflect specific multi-turn/code workloads and hardware clusters; exact TCO savings depend on workload ISL/OSL mix and interconnect speed.
