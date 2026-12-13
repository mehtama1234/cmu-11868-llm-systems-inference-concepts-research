# SOTA Taxonomy: Topics, Subtopics, Research Problems & Solution Approaches (2025–2026 LLM Systems & Inference)

> **Epistemic Status:** `review_status: "draft_awaiting_meaning_review"` · `claims_allowed: false`  
> **Inspection Scope:** `selected_sections_read` across 35 SHA-256 pinned CMU 11-868 (Spring 2026) PDFs (`raw-material/auto-ingested/`), 6 verified frontier sources (`raw-material/frontier-sources/`), and 8 deterministic Zero-GPU verification labs (`data/exports/lab-verification-results.json`).  
> **Machine-Readable Companion:** [`analysis/survey/sota-map.json`](sota-map.json) · **Interactive Explorer:** [`site/index.html#sota-map`](../../site/index.html#sota-map)

This taxonomy maps the 2025–2026 LLM Systems & Inference landscape into **8 Topics × 4 Subtopics (= 32 Subtopics)**. Every subtopic states the concrete **research problem**, pairs each **solution approach** with the physical or systems bottleneck it removes, names **what still breaks (open gap)**, and cites only verified local files in this repository.

---

## Master Overview (8 Topics × 32 Subtopics)

| # | Topic | Fundamental Limit | 4 Subtopics |
| :-: | :--- | :--- | :--- |
| 01 | [GPU Hardware Roofline & IO-Aware Kernels](#01-gpu-hardware-roofline-and-io-aware-kernels) | `waiting_or_movement` | Roofline Arithmetic Intensity; HBM vs SRAM Tiling; FlashAttention-2/3/4; Pallas/SplashAttention & Triton Compilation |
| 02 | [KV-Cache Memory & PagedAttention](#02-kv-cache-memory-and-pagedattention) | `boundary_constraint` | Contiguous Fragmentation; PagedAttention Virtual Blocks; Copy-on-Write Beam & Prefix Sharing; KV-Cache Quantization & Eviction |
| 03 | [Scheduling, Continuous Batching & Prefix Reuse](#03-scheduling-continuous-batching-and-prefix-reuse) | `waiting_or_movement` | Iteration-Level Orca Batching; Chunked Prefill; SGLang RadixAttention Prefix Trees; Cache-Aware Request Routing |
| 04 | [Prefill–Decode Disaggregation](#04-prefill-decode-disaggregation) | `feedback_or_delay` | Compute-Bound Prefill vs Bandwidth-Bound Decode Interference; DistServe xPyD Placement; KV Transfer Over NVLink & RDMA; Elastic P/D Autoscaling |
| 05 | [Distributed KV-Cache Pools & Offloading](#05-distributed-kv-cache-pools-and-offloading) | `waiting_or_movement` | Mooncake KVCache-Centric Architecture; LMCache CPU/DRAM/SSD Tiering; RDMA Transfer Engine Crossover vs Recomputation; Multi-Turn Agent Context Reuse |
| 06 | [Speculative Decoding & Fast Verification](#06-speculative-decoding-and-fast-verification) | `feedback_or_delay` | Draft-and-Verify Math; Tree Attention & EAGLE-3 Feature Drafting; Multi-Token Prediction Heads & Engine Integration; Batch-Size & Domain-Shift Failure Regimes |
| 07 | [Mixture-of-Experts (MoE) & Parallelism](#07-moe-and-parallelism) | `boundary_constraint` | Tensor vs Pipeline vs Expert Parallelism; Zipf Routing Skew & Straggler Barriers; Capacity Factor vs Token Dropping; Hierarchical All-to-All Communication |
| 08 | [Production Serving Control Planes & SLO Goodput](#08-production-serving-control-planes-and-slo-goodput) | `incentive_or_proxy_gap` | Goodput vs Raw Throughput; TTFT/TPOT Tail Latency SLOs; NVIDIA Dynamo Disaggregated Orchestration; $/M Good-Token Unit Economics |

---

<a id="01-gpu-hardware-roofline-and-io-aware-kernels"></a>
## 01. GPU Hardware Roofline & IO-Aware Kernels

- **Fundamental Limit:** `waiting_or_movement`
- **Core Why Question:** Why do GPUs sit idle waiting for memory even when Tensor Cores have trillions of operations per second available, and how do tiled attention kernels keep math units fed?
- **Paired MML Theme:** [`mml/01-gpu-memory-roofline-and-flashattention.md`](../../mml/01-gpu-memory-roofline-and-flashattention.md)

### 01.1 Roofline Arithmetic Intensity

**Research Problem:** Compute speeds have grown far faster than High Bandwidth Memory (HBM) speeds (A100 624 TFLOPS / 2 TB/s to H100 1,979 TFLOPS / 3.2–3.35 TB/s to B200 4,500 TFLOPS / 7.7 TB/s in FP16/BF16). Kernels that perform few math operations per byte read from HBM stall on the memory wall: a naive FP32 matrix multiply on A100-80G PCIe runs at 0.25 FLOP/byte, reaching only 483.75 GFLOP/s (2.48% of peak FP32).

**Solution Approaches:**
- Roofline profiling: measure each kernel's arithmetic intensity (FLOPs per HBM byte) against the GPU ridge point (590.7 FLOP/byte for H100 FP16 in Lab 01) before optimizing.
- Operator fusion: merge adjacent elementwise operations (layer norm, residual add, activation, softmax) into a single kernel so intermediate tensors never make extra round trips to HBM.
- Batching and low-precision weights: raise operational intensity during decode by amortizing weight reads across larger batches and shrinking bytes moved per parameter.

**What Still Breaks (Open Gap):** Single-token autoregressive decode (query length 1) has very low arithmetic intensity per request; even fused kernels stay memory-bandwidth-bound until batch sizes grow large enough to cross the ridge point.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.txt`, `raw-material/auto-ingested/llmsys-04-gpu-acceleration-48ffa5768ba62c54138f0a71ca2b68b8.txt`, `data/exports/lab-verification-results.json`

### 01.2 HBM vs SRAM Tiling

**Research Problem:** Standard attention materializes the full N×N score and probability matrices in slow global HBM (32 MB per head at N=4096 in FP16), forcing O(N^2) HBM reads and writes that drown out matrix-multiply compute.

**Solution Approaches:**
- Block tiling into on-chip SRAM: load small tiles of Q, K, and V into fast on-chip shared memory (SRAM), compute partial dot products there, and never write the N×N matrix to HBM.
- Online softmax rescaling: track running row-wise max and sum-of-exponentials statistics (only 0.0156 MB vs 32 MB at N=4096 in Lab 01) so exact softmax is accumulated in one pass, matching exact attention to 1.94e-16 max error while cutting HBM I/O by 2.00x at N=4096.
- Activation recomputation in backward pass: store only the O(N) softmax normalization statistics and recompute attention tiles in SRAM during backpropagation instead of storing O(N^2) activations in HBM.

**What Still Breaks (Open Gap):** On-chip SRAM capacity is tiny relative to HBM; larger head dimensions or extra masking metadata shrink tile sizes, lowering reuse and pushing kernels back toward HBM-bound behavior.

**Verified Local Sources:** `raw-material/auto-ingested/2205-14135.txt`, `raw-material/auto-ingested/llmsys-03-gpu-programming2-b82b6ffdf554494747d00ce7ac606c3b.txt`, `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt`, `data/exports/lab-verification-results.json`

### 01.3 FlashAttention-2/3/4

**Research Problem:** Hardware capabilities scale unevenly across GPU generations. FlashAttention-2 drops from 70% utilization on A100 to 35–40% on H100 because it misses asynchronous Hopper primitives, while on Blackwell GPUs matmul speed outpaces exponential units (MUFU.EX2) and shared memory bandwidth.

**Solution Approaches:**
- FlashAttention-3 (Hopper): overlap asynchronous WGMMA matrix math with TMA data loads using inter-warpgroup pingpong scheduling (580 to 640 TFLOPS), 2-stage GEMM/softmax overlap (640 to 670 TFLOPS), persistent kernels with longest-processing-time-first causal load balancing (730–750 TFLOPS BF16; up to 1.3 PFLOPS FP8), and FP8 Hadamard incoherent processing.
- FlashAttention-4 (Blackwell, MLSys 2026): co-design algorithm and pipeline for asymmetric scaling using query-tile pingpong pipelines, Chebyshev polynomial exp emulation to relieve exponential-unit stalls, online softmax that skips 90% of rescaling (up to 1,600 TFLOPS forward), and 2-CTA MMA cooperation in backward pass (4x over unoptimized FA2).
- Decode-specific extensions: Flash-Decoding splits along the KV sequence length to occupy all SMs at short query lengths, while GQA packing groups multiple query heads per KV head to fill 64-wide WGMMA tiles.

**What Still Breaks (Open Gap):** Peak kernel performance relies on architecture-specific instructions (WGMMA, TMA, 2-CTA MMA) and hand-tuned L2 swizzling, so kernels must be re-engineered for every new GPU generation.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt`, `raw-material/auto-ingested/2205-14135.txt`

### 01.4 Pallas/SplashAttention & Triton Compilation

**Research Problem:** Hand-writing CUDA/CUTLASS kernels for every attention mask (causal, sliding window, document segment IDs) and hardware backend (NVIDIA GPUs vs Google TPUs) is slow and brittle, yet generic graph compilers (like vanilla XLA) often spill attention logits back to HBM.

**Solution Approaches:**
- Pallas on TPU/GPU: expose explicit memory hierarchy (HBM, VMEM, SMEM), BlockSpec partitioning, and asynchronous DMA pipelining inside Python/JAX so developers write fused tiled kernels without raw assembly.
- SplashAttention: precompute a sparse execution map (MaskInfo) for joint causal, local, and segment-ID masks so completely masked-out blocks are skipped instead of loaded from HBM.
- Triton and CuTe-DSL: compile Python-embedded tile programs (used in vLLM MRV2 input preparation and FA4-backed FlexAttention, delivering 2.7–3.0x FlexAttention speedup) to generate fused kernels for custom masks and serving ops.

**What Still Breaks (Open Gap):** Compiler-generated kernels still lag hand-tuned assembly on brand-new hardware features (such as Hopper TMA warp specialization or Blackwell 2-CTA MMA) until compiler abstractions catch up.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-12-introduction-to-jax-xla-tpu-f0450caf9e7e6707c009f7f779.txt`, `raw-material/auto-ingested/llmsys-13-pallas-splash-attention-srinath-mandalapu-b0bc7990950b.txt`, `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt`, `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`

---

<a id="02-kv-cache-memory-and-pagedattention"></a>
## 02. KV-Cache Memory & PagedAttention

- **Fundamental Limit:** `boundary_constraint`
- **Core Why Question:** Why does GPU memory run out of room long before all real tokens fill it, and how does virtual paging raise feasible serving batch size?
- **Paired MML Theme:** [`mml/02-kv-cache-and-pagedattention-vllm.md`](../../mml/02-kv-cache-and-pagedattention-vllm.md)

### 02.1 Contiguous Fragmentation

**Research Problem:** Each cached token stores per-layer Key and Value vectors (roughly 1 MB/token, or 2.5 MB/token in FP32 for LLaMA3-70B = 20 GB at 8K context). Because output length is unknown at arrival, pre-allocating one contiguous HBM slab up to max_seq_len wastes 60–80% of KV memory through internal over-reservation and external gaps (72.61% waste in Lab 02).

**Solution Approaches:**
- Dynamic on-demand allocation: stop reserving max_seq_len upfront and allocate memory only as new tokens are generated.
- Decouple logical sequence continuity from physical HBM layout: let a sequence's tokens live in scattered physical locations so variable-length requests never leave unusable memory holes.

**What Still Breaks (Open Gap):** Even with zero fragmentation, total GPU HBM is a hard physical boundary; long contexts and sparse MoE models (which need 32–48x larger decode batches to saturate experts) still hit absolute capacity limits under burst traffic.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`, `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md`, `data/exports/lab-verification-results.json`

### 02.2 PagedAttention Virtual Blocks

**Research Problem:** Standard GPU attention kernels assume each sequence's K and V tensors sit in one contiguous address range, preventing non-contiguous memory allocation.

**Solution Approaches:**
- OS-style virtual paging (vLLM PagedAttention): divide each sequence's KV cache into fixed-size logical blocks (commonly 16 tokens) mapped via a per-request block table to non-contiguous physical HBM blocks, cutting KV waste from 72.61% to 1.66% and lifting feasible batch size from 6 to 21 requests (3.50x) in Lab 02.
- Preemption via swap or recompute: when physical blocks run out under traffic spikes, evict lowest-priority requests by swapping blocks to CPU DRAM or discarding and recomputing them later as a fast parallel prefill.
- Piecewise CUDA Graphs + async scheduling: once paging raises batch size and step times drop to 5–10 ms, move input prep to Triton kernels and schedule one step ahead so 1 ms of Python host overhead does not cut throughput by 20%.

**What Still Breaks (Open Gap):** Block-table pointer chasing adds 5–10% custom attention kernel latency overhead, and preemption under heavy overload still causes sudden tail-latency spikes.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`, `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md`, `data/exports/lab-verification-results.json`

### 02.3 Copy-on-Write Beam & Prefix Sharing

**Research Problem:** Parallel sampling, beam search, and shared system prompts duplicate identical prefix KV tensors across sequences, wasting HBM capacity and memory bandwidth.

**Solution Approaches:**
- Reference-counted physical blocks: map logical block tables of multiple sequences or beams to the same physical KV blocks for shared prefixes.
- Copy-on-Write (CoW) on divergence: only duplicate a physical block when two sequences write different next tokens into the same trailing block, saving 60.0% of blocks on beam-4 decoding in Lab 02 and enabling up to 3.5x throughput at beam width 6 on OPT-13B/Alpaca.

**What Still Breaks (Open Gap):** Sharing only helps when sequences share exact token-aligned prefixes; small edits early in a prompt break block identity and force separate physical blocks.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`, `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md`, `data/exports/lab-verification-results.json`

### 02.4 KV-Cache Quantization & Eviction

**Research Problem:** At 32K–128K+ context lengths, even zero-fragmentation FP16 KV caches consume tens of gigabytes per request and dominate HBM bandwidth during decode.

**Solution Approaches:**
- Low-bit quantization (INT8/FP8/INT4): compress weights and KV activations using outlier-aware mixed precision (LLM.int8()) or block-wise second-order quantization (GPTQ) to cut HBM footprint and bytes streamed per decode step.
- Structured eviction & compression: evict least-recently-used unreferenced prefix blocks under memory pressure (LRU) or compress KV blocks with distribution-aware coding (such as CacheGen 4x compression in Lab 05) when moving across memory tiers.

**What Still Breaks (Open Gap):** Extreme activation outliers degrade naive low-bit quantization accuracy, while aggressive token eviction is lossy and can drop critical facts needed in long-context needle-in-a-haystack or multi-turn reasoning.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-19-quantization-da7a2abad092c802b03672ce1cc7bee9.txt`, `raw-material/auto-ingested/llmsys-20-quantization2-ba573d7e5d82e68027bbd3a92c3cd819.txt`, `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`, `data/exports/lab-verification-results.json`

---

<a id="03-scheduling-continuous-batching-and-prefix-reuse"></a>
## 03. Scheduling, Continuous Batching & Prefix Reuse

- **Fundamental Limit:** `waiting_or_movement`
- **Core Why Question:** Why do static batches waste over half of GPU capacity waiting on stragglers and recomputing identical prompts, and how do modern schedulers keep every slot busy?
- **Paired MML Theme:** [`mml/03-continuous-batching-and-radixattention.md`](../../mml/03-continuous-batching-and-radixattention.md)

### 03.1 Iteration-Level Orca Batching

**Research Problem:** Request-level static batching locks a group of requests together until the single longest sequence finishes, leaving finished slots idle (42.42% slot utilization in Lab 03) and forcing newly arrived requests to wait in the queue.

**Solution Approaches:**
- Iteration-level scheduling (Orca, OSDI 2022): run the scheduler after every single token-generation step, immediately retiring finished sequences and inserting waiting requests into freed slots, lifting slot utilization from 42.42% to 84.22% (1.99x fewer iterations) in Lab 03.
- Selective batching: batch parameter-heavy linear, MLP, and layer-norm operations across all active requests regardless of sequence length, while running attention separately per request (yielding 36.9x throughput at equal latency on GPT-3 175B vs FasterTransformer).
- Overlapped zero-overhead CPU scheduling: run CPU batch assembly one step ahead of GPU execution via CUDA streams/events, delivering 1.3x speedup over blocking schedulers.

**What Still Breaks (Open Gap):** Inserting a long new prompt directly into an active decode batch stalls every ongoing decode token in that iteration, trading higher utilization for worse decode jitter.

**Verified Local Sources:** `raw-material/auto-ingested/osdi22-yu.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `data/exports/lab-verification-results.json`

### 03.2 Chunked Prefill

**Research Problem:** When a 4K–32K token prompt enters a continuous batch, running its full prefill in one step blocks all concurrent decode requests for hundreds of milliseconds, violating Time Per Output Token (TPOT) targets.

**Solution Approaches:**
- Slice long prompts into fixed-size token chunks: piggyback one prefill chunk alongside active decode tokens in each iteration so mixed batches stay near the GPU compute roofline without starving decode.
- Token-budgeted scheduling: cap total tokens processed per forward step (prefill chunk tokens + decode tokens) to bound iteration time and smooth inter-token latency.

**What Still Breaks (Open Gap):** Chunked prefill still couples prefill and decode on the same GPU weights and parallelism plan; under heavy prefill load, repeated chunk passes still degrade TPOT and add extra KV read traffic across chunks.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`, `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/auto-ingested/llmsys-30-serving-c4a70ab21cde01fb60068a256c6e163a.txt`

### 03.3 SGLang RadixAttention Prefix Trees

**Research Problem:** Multi-turn chats, coding agents, few-shot prompts, and shared-document RAG repeatedly submit long shared prefixes; discarding KV caches after each request wastes prefill FLOPs and HBM bandwidth recomputing identical states.

**Solution Approaches:**
- CPU-managed radix tree (SGLang RadixAttention, NeurIPS 2024): retain finished KV block pointers in a compressed prefix trie where edges are variable-length token sequences and nodes point to paged GPU KV blocks.
- Longest-prefix match with LRU eviction: match incoming prompts against the radix tree, pin active nodes via reference counts, compute prefill only for the uncached suffix, and evict unreferenced leaf nodes in LRU order when HBM fills.
- Longest-prefix-first queue reordering: reorder waiting requests by matched prefix length to harvest cached KV blocks before eviction (contributing to up to 6.4x throughput on multi-call structured workloads).

**What Still Breaks (Open Gap):** Prefix reuse drops to near-zero on single-shot unrelated prompts, single-GPU HBM thrashes when concurrent sessions exceed memory, and unbounded longest-prefix-first reordering can starve requests with unique prompts.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md`, `data/exports/lab-verification-results.json`

### 03.4 Cache-Aware Request Routing

**Research Problem:** In multi-replica clusters, standard round-robin load balancers scatter consecutive turns of the same conversation across different GPUs, destroying local prefix cache locality and forcing redundant prefills.

**Solution Approaches:**
- Prefix-aware replica routing: maintain an approximate global index of cached prefixes across workers and route incoming requests to the replica with the longest matching prefix (raising hit rate from 20% to 75% and throughput from 82,665 to 158,596 tok/s in CMU Lecture 22; and 64.0% to 76.0% in Lab 03).
- Load-balanced cache-aware routing (SGLang router / NVIDIA Dynamo Smart Router): combine predicted prefix-match savings with live queue depth and KV-memory load so routing avoids overloading hot replicas.

**What Still Breaks (Open Gap):** Popular shared prefixes (like a viral system prompt or shared RAG corpus) can hot-spot a single replica, forcing a delicate trade-off between cache hit rate and cluster-wide queue balance.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md`, `raw-material/frontier-sources/05-nvidia-dynamo.md`, `data/exports/lab-verification-results.json`

---

<a id="04-prefill-decode-disaggregation"></a>
## 04. Prefill–Decode Disaggregation

- **Fundamental Limit:** `feedback_or_delay`
- **Core Why Question:** Why does mixing compute-heavy prompt reading with memory-bound token generation on the same GPU break latency guarantees, and when does splitting them into separate pools win?
- **Paired MML Theme:** [`mml/04-prefill-decode-disaggregation-distserve.md`](../../mml/04-prefill-decode-disaggregation-distserve.md)

### 04.1 Compute-Bound Prefill vs Bandwidth-Bound Decode Interference

**Research Problem:** Prefill executes large compute-bound GEMMs where a single prompt saturates GPU FLOPs, whereas decode executes memory-bandwidth-bound GEMVs that need large batches. Colocating them creates bidirectional interference: arriving prefills spike ongoing decode TPOT (37.6 ms P99 vs 35 ms SLO, dropping attainment to 10.0% in Lab 04), while decode batches delay prefill TTFT.

**Solution Approaches:**
- Physical phase separation: isolate prefill workers and decode workers onto distinct GPU pools so incoming long prompts never interrupt active decode streams (cutting P99 TPOT from 37.6 ms to 23.0 ms and raising SLO attainment from 10.0% to 100.0% in Lab 04).
- Phase-tailored parallelism: assign different TP/PP/DP/EP layouts to each pool (for example, DeepSeek-V3 uses 4 TP/SP + 8 DP + 32 EP on prefill vs 4 TP/SP + DP80 + EP320 on decode) instead of over-provisioning one shared layout.

**What Still Breaks (Open Gap):** Disaggregation duplicates full model weights across prefill and decode pools; on small 1–2 GPU clusters or short-prompt workloads, weight duplication and transfer latency can erase interference savings.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/frontier-sources/03-distserve-osdi24.md`, `data/exports/lab-verification-results.json`

### 04.2 DistServe xPyD Placement

**Research Problem:** Splitting prefill and decode introduces a resource-allocation puzzle: picking the wrong ratio of Prefill to Decode instances (xPyD) or wrong parallelism plan leaves one pool saturated while the other sits idle.

**Solution Approaches:**
- Goodput-driven placement search (DistServe, OSDI 2024): search over xPyD instance counts and per-phase TP/PP configurations to maximize per-GPU SLO goodput (delivering 2.0–4.48x per-GPU goodput over vanilla vLLM, and up to 7.4x more requests or 12.6x tighter SLOs at >90% attainment).
- Cluster-topology-aware placement: on high-bandwidth InfiniBand clusters, optimize prefill and decode independently; on lower-bandwidth clusters, co-locate matching pipeline stages of prefill and decode on the same node so KV transfer stays inside intra-node NVLink.

**What Still Breaks (Open Gap):** Static xPyD placement relies on profiled prompt/output length distributions; sudden workload shifts (such as moving from long-prompt RAG to long-output reasoning) strand capacity in the wrong pool.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/frontier-sources/03-distserve-osdi24.md`, `data/exports/lab-verification-results.json`

### 04.3 KV Transfer Over NVLink & RDMA

**Research Problem:** After a prefill worker computes the initial KV cache and first token, every byte of that KV cache must be shipped to a decode worker before token 2 can be generated; slow transfers add directly to TTFT or stall decode.

**Solution Approaches:**
- Layer-by-layer pipelined migration: stream each transformer layer's KV cache asynchronously as soon as that layer finishes prefill rather than waiting for the entire prompt pass to complete.
- High-bandwidth zero-copy transport (NVLink, GPUDirect RDMA, NIXL): keep KV transfers on NVLink (intra-node) or InfiniBand/RoCE RDMA (inter-node); on a 175B model on A100s, even PCIe transfer is shorter than one decode step, and NVLink/RDMA makes transfer overhead minor (8 ms in Lab 04).

**What Still Breaks (Open Gap):** For very long contexts (32K–128K+ tokens) over congested inter-node fabrics without RDMA, KV transfer volume scales linearly with prompt length and can saturate network links or blow past TTFT budgets.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/frontier-sources/03-distserve-osdi24.md`, `raw-material/frontier-sources/05-nvidia-dynamo.md`

### 04.4 Elastic P/D Autoscaling

**Research Problem:** Production traffic fluctuates across the day in both arrival rate and prompt-to-output ratio; fixed xPyD pools either over-provision expensive GPUs or fail SLAs during bursts.

**Solution Approaches:**
- Real-time SLO-driven pool rebalancing (NVIDIA Dynamo Planner): monitor live TTFT, TPOT, and queue depths to dynamically scale prefill and decode worker pools independently against SLA targets.
- Role-switching and fault-tolerant orchestration: drain in-flight decode sequences gracefully before converting idle decode GPUs to prefill (or vice versa) while preserving KV-cache routing state across worker restarts.

**What Still Breaks (Open Gap):** Draining long-running decode sessions and warming up model weights or KV caches on newly added workers takes seconds to minutes, creating a lag window during sharp traffic spikes.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/frontier-sources/05-nvidia-dynamo.md`

---

<a id="05-distributed-kv-cache-pools-and-offloading"></a>
## 05. Distributed KV-Cache Pools & Offloading

- **Fundamental Limit:** `waiting_or_movement`
- **Core Why Question:** When a single GPU cannot hold datacenter-scale conversation and document KV state, when is fetching cached KV across CPU/DRAM/SSD/RDMA actually faster than recomputing it?
- **Paired MML Theme:** [`mml/05-distributed-kv-pools-mooncake-lmcache.md`](../../mml/05-distributed-kv-pools-mooncake-lmcache.md)

### 05.1 Mooncake KVCache-Centric Architecture

**Research Problem:** Long-context services (such as Moonshot AI's Kimi with up to 2M-character inputs) overflow GPU HBM and face severe overload bursts where naive queuing causes cascading SLO collapses across the cluster.

**Solution Approaches:**
- Cluster-wide disaggregated KV store (Mooncake, FAST 2025 Best Paper): pool underutilized CPU, host DRAM, NVMe SSD, and RDMA NICs across GPU servers into a shared KV-cache pool decoupled from prefill/decode compute.
- Global Conductor scheduler with prediction-based early rejection: schedule requests jointly on KV locality and compute load, and reject requests predicted to miss SLOs before they waste prefill cycles (yielding up to 525% higher simulated SLO throughput and 75% more real Kimi requests).

**What Still Breaks (Open Gap):** Early rejection protects cluster stability but requires accurate load/latency prediction and graceful client-side backoff; mispredicted rejections either drop servable traffic or allow overload cascades.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt`, `raw-material/frontier-sources/04-mooncake-fast25.md`

### 05.2 LMCache CPU/DRAM/SSD Tiering

**Research Problem:** GPU HBM is expensive and scarce, so keeping idle multi-turn or document KV caches in HBM starves active decode batches, yet evicting them completely forces full prefill recomputation on the next turn.

**Solution Approaches:**
- Hierarchical KV tiering (LMCache / Dynamo KVBM): spill cold KV blocks from GPU HBM down to host DRAM, local NVMe SSD, and remote network storage, then stream them back asynchronously on cache hits.
- KV compression & non-prefix CacheBlend (EuroSys 2025): compress KV tensors (e.g., CacheGen 4x compression in Lab 05) to shrink link pressure, and selectively recompute only high-attention tokens so cached RAG document chunks can be reused even when their prompt order changes.

**What Still Breaks (Open Gap):** PCIe and NVMe SSD bandwidths lag HBM by orders of magnitude; without asynchronous prefetching or compression, tiering from slow storage stalls TTFT worse than local recomputation, and lossy blending requires careful accuracy gating.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`, `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/frontier-sources/05-nvidia-dynamo.md`, `data/exports/lab-verification-results.json`

### 05.3 RDMA Transfer Engine Crossover vs Recomputation

**Research Problem:** Offloading KV cache across nodes converts a compute problem back into a data-movement problem; if network transfer takes longer than local prefill, remote caching actively slows down TTFT.

**Solution Approaches:**
- Explicit bandwidth crossover budgeting: compare remote fetch time against local prefill compute time before fetching; Lab 05 shows that for a 32K-token prefix (10.24 GB KV, 2,752.0 ms local recompute), remote fetch only wins above 3.75 GB/s.
- GPUDirect RDMA Transfer Engine (Mooncake / NIXL): bypass host CPU copies over multi-NIC RoCE/InfiniBand; at 190 GB/s RoCE, hit TTFT drops to 76.73 ms (35.87x speedup), whereas 1.25 GB/s TCP takes 8,214.83 ms (0.34x, slower than recomputing) unless paired with 4x compression (1.32x).

**What Still Breaks (Open Gap):** Clusters without high-speed RDMA (100–400 Gbps+) or under heavy cross-tenant network congestion fall below the crossover bandwidth, making local recomputation faster than remote KV lookup.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt`, `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`, `raw-material/frontier-sources/04-mooncake-fast25.md`, `data/exports/lab-verification-results.json`

### 05.4 Multi-Turn Agent Context Reuse

**Research Problem:** Multi-turn chat, coding assistants, and tool-using agents repeatedly append short tool outputs to long conversation histories across seconds or minutes of think time, making GPU-only KV caches too short-lived.

**Solution Approaches:**
- Cross-request persistent KV pooling: persist conversation and tool-context KV blocks in cluster DRAM/SSD between agent turns so returning turns skip 70–90% of prefill compute (cutting expected TTFT from 2,752.0 ms to 879.31 ms at 70% hit rate and 344.26 ms at 90% in Lab 05).
- Structured program & RAG context sharing: combine SGLang prefix trees with LMCache cross-node sharing so multiple agent branches and tool calls read one shared KV representation.

**What Still Breaks (Open Gap):** Agent workflows that mutate system prompts, summarize history mid-session, or inject dynamic timestamps near the start of a prompt invalidate prefix hashes and wipe out cached KV reuse.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`, `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `data/exports/lab-verification-results.json`

---

<a id="06-speculative-decoding-and-fast-verification"></a>
## 06. Speculative Decoding & Fast Verification

- **Fundamental Limit:** `feedback_or_delay`
- **Core Why Question:** Why does serial token-by-token generation leave Tensor Cores underused at low batch sizes, and how can parallel verification speed up decoding without changing the model's exact output distribution?
- **Paired MML Theme:** [`mml/06-speculative-decoding-and-draft-verification.md`](../../mml/06-speculative-decoding-and-draft-verification.md)

### 06.1 Draft-and-Verify Math

**Research Problem:** Autoregressive generation has a strict serial dependency: token t+1 cannot start until token t finishes, forcing a full HBM weight read of the target model for every single output token.

**Solution Approaches:**
- Lossless speculative sampling: use a cheap draft model to propose k candidate tokens serially, then score all k+1 positions in one parallel target-model forward pass using idle Tensor Core FLOPs.
- Modified rejection sampling: accept each draft token with probability min(1, p_target/p_draft) and sample from the normalized residual distribution upon the first rejection, guaranteeing the exact target distribution with at least 1 accepted token per verification step (3.162x speedup at alpha=0.85, k=8 and 3.864x at alpha=0.90, k=12 in Lab 06).

**What Still Breaks (Open Gap):** Each rejected draft token wastes drafting time and KV/compute verification work; optimal draft length k depends sharply on the live acceptance rate alpha.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt`, `raw-material/frontier-sources/06-eagle3-speculators.md`, `data/exports/lab-verification-results.json`

### 06.2 Tree Attention & EAGLE-3 Feature Drafting

**Research Problem:** Linear draft chains fail on the first wrong guess, while earlier feature-level drafters (EAGLE-1/2) hit a ceiling where adding more draft training data stopped improving acceptance rates.

**Solution Approaches:**
- Tree-structured candidate verification: draft a branching tree of likely token continuations and verify the entire tree in one parallel target pass using a custom tree attention mask to raise expected accepted length.
- EAGLE-3 direct token prediction + multi-layer fusion (arXiv:2503.01840): replace feature-prediction loss with direct token prediction fusing low-, mid-, and high-level target hidden states, plus training-time test (simulating multi-step draft rollout during training), restoring draft data scaling (up to 6.5x batch-1 speedup, 1.4x over EAGLE-2, and 1.38x at batch 64 in SGLang).

**What Still Breaks (Open Gap):** Maintaining and training target-specific EAGLE-3 draft heads adds operational complexity whenever base models are updated or fine-tuned, and large verification trees increase attention/KV overhead.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `raw-material/frontier-sources/06-eagle3-speculators.md`

### 06.3 Multi-Token Prediction Heads & Engine Integration

**Research Problem:** Hosting a separate draft model complicates memory management and KV synchronization, while variable accepted-token counts per step break asynchronous CPU-GPU serving pipelines.

**Solution Approaches:**
- Lightweight native draft / multi-token prediction heads: attach small prediction heads directly to the target model's hidden states so drafting shares the target model's representation without maintaining a separate full-size draft KV cache.
- GPU-native rejection sampling & grammar masks (vLLM Speculators / SGLang SpecForge + XGrammar): execute rejection sampling and compiled finite-state grammar constraints directly on the GPU so asynchronous one-step-ahead CPU schedulers do not stall waiting for host-device syncs.

**What Still Breaks (Open Gap):** Integrating variable-length speculative acceptance with Piecewise CUDA Graphs, continuous batching, and constrained decoding increases serving-engine complexity and can introduce subtle padding overhead.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `raw-material/frontier-sources/06-eagle3-speculators.md`

### 06.4 Batch-Size & Domain-Shift Failure Regimes

**Research Problem:** Speculative decoding relies on idle Tensor Core compute and high draft alignment; when either assumption breaks, speculation becomes slower than standard decoding.

**Solution Approaches:**
- Dynamic batch-size gating: disable or shorten speculative lookahead k as decode batch size approaches the GPU compute roofline, where verifying extra draft tokens competes directly with useful batch FLOPs (EAGLE-3 surpasses vanilla vLLM up to batch 56 and SGLang at batch 64 before compute saturation narrows gains).
- Adaptive acceptance-rate throttling: shrink k automatically on high-entropy or out-of-domain prompts; Lab 06 demonstrates that at poor alignment (alpha=0.30, k=12), wasted draft rollouts cut speed to 0.74x (54.04 vs 40.0 ms/token).

**What Still Breaks (Open Gap):** Mixed production batches combine high-predictability code requests with high-temperature creative prompts in the same step, making a single global draft length k suboptimal for half the batch.

**Verified Local Sources:** `raw-material/frontier-sources/06-eagle3-speculators.md`, `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt`, `data/exports/lab-verification-results.json`

---

<a id="07-moe-and-parallelism"></a>
## 07. Mixture-of-Experts (MoE) & Parallelism

- **Fundamental Limit:** `boundary_constraint`
- **Core Why Question:** Why does scaling model capacity via sparse Mixture-of-Experts turn single-GPU memory walls into cluster-wide load-balance and All-to-All communication bottlenecks?
- **Paired MML Theme:** [`mml/07-moe-routing-and-tensor-expert-parallelism.md`](../../mml/07-moe-routing-and-tensor-expert-parallelism.md)

### 07.1 Tensor vs Pipeline vs Expert Parallelism

**Research Problem:** Frontier dense and MoE models (such as DeepSeek-V3 at 671B total parameters or Kimi K2.5 at 1T+ parameters / 600+ GB quantized) exceed single-GPU HBM capacity (80–192 GB), forcing weights and activations to be split across many GPUs with different communication costs.

**Solution Approaches:**
- Tensor & Sequence Parallelism (TP/SP): shard individual weight matrices across intra-node GPUs connected by high-bandwidth NVLink (112.5+ GB/s) to cut per-token latency, at the cost of AllReduce syncs every layer.
- Pipeline Parallelism (PP) & ZeRO sharding: split layers across nodes (PP) or partition optimizer/gradient/parameter states across data-parallel ranks (ZeRO) when inter-node bandwidth is lower, trading pipeline bubbles or gather traffic for memory capacity.
- Expert Parallelism (EP): place distinct MoE experts on different GPUs (e.g., DeepSeek-V3 EP32 prefill, EP320 decode) while keeping attention replicated or TP-sharded, requiring 32–48x larger decode batch sizes so each sparse expert receives enough tokens to stay compute-efficient.

**What Still Breaks (Open Gap):** Wide Expert Parallelism spans dozens of nodes, amplifying tail-latency sensitivity to any single slow GPU or network link and making cluster-wide fault tolerance much harder than small-TP deployments.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-16-model-parallel-83b41612547620ee0e172caa1ee448ed.txt`, `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`, `raw-material/auto-ingested/llmsys-18-zero-20eb6c8d8c1e7092e1b922abf03d8cdd.txt`, `raw-material/auto-ingested/1910-02054.txt`, `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`

### 07.2 Zipf Routing Skew & Straggler Barriers

**Research Problem:** Real text tokens do not route uniformly across MoE experts; popular experts absorb far more tokens than average, and synchronous All-to-All barriers force every GPU to wait for the single hottest expert (in Lab 07 under Zipf skew s=0.9 across 16 EP ranks, the hottest expert takes 4.2x mean load, inflating layer latency from 2.608 ms to 7.856 ms).

**Solution Approaches:**
- Auxiliary load-balancing losses & bias-based routing: penalize uneven expert utilization during training (Switch Transformer / GShard) or adjust routing biases dynamically without distorting language-modeling gradients (DeepSeek-V3).
- Redundant hot-expert placement: replicate the most frequently selected experts across multiple GPUs during inference (e.g., redundant experts in DeepSeek-V3 wide-EP decode) so hot traffic splits across ranks.

**What Still Breaks (Open Gap):** Routing skew shifts dynamically with domain and prompt content (code vs math vs chat); static redundant expert placement lags sudden domain bursts and consumes extra HBM for duplicate expert weights.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`, `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `data/exports/lab-verification-results.json`

### 07.3 Capacity Factor vs Token Dropping

**Research Problem:** To bound straggler latency and fixed-size tensor buffers, MoE layers can cap how many tokens each expert accepts per step (capacity factor), creating a direct conflict between predictable latency and model quality.

**Solution Approaches:**
- Capacity-factor capping: enforce a hard per-expert buffer limit (such as 1.25x or 1.50x mean load) so straggler compute time stays bounded; in Lab 07, a 1.25x cap cuts skewed layer latency from 7.856 ms down to 3.018 ms.
- Dropless MoE kernels (grouped GEMM / dynamic padding) & shared experts: use variable-length grouped matrix-multiply kernels to process all routed tokens without dropping, paired with always-active shared experts (DeepSeek MoE) to stabilize quality.

**What Still Breaks (Open Gap):** Hard capacity caps drop overflow tokens (26.69% token assignments dropped at 1.25x cap under Zipf s=0.9 in Lab 07), degrading output accuracy, while dropless execution re-exposes the full straggler latency tail.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`, `data/exports/lab-verification-results.json`

### 07.4 Hierarchical All-to-All Communication

**Research Problem:** Flat All-to-All dispatch sends small token messages from every GPU to every other GPU across slow inter-node links; as EP degree scales from 8 to 64+ ranks, cross-node communication overtakes expert compute (flat All-to-All rises to 3.13 ms vs 0.97 ms hierarchical at EP=64 in Lab 07).

**Solution Approaches:**
- Hierarchical two-stage All-to-All: aggregate tokens locally over fast intra-node NVLink first, perform fewer larger inter-node transfers across InfiniBand/RoCE, and scatter locally on destination nodes (3.23x lower All-to-All latency at EP=64 in Lab 07).
- Overlap communication with compute (DeepEP / dual-microbatch pipelining): use specialized low-latency RDMA All-to-All kernels and split batches into microbatches so one microbatch's token dispatch overlaps with the other's attention or FFN compute.

**What Still Breaks (Open Gap):** Microbatch overlapping requires sufficient batch size to split cleanly; at low traffic or tight latency budgets, network propagation delay and synchronization barriers remain exposed.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`, `raw-material/auto-ingested/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.txt`, `data/exports/lab-verification-results.json`

---

<a id="08-production-serving-control-planes-and-slo-goodput"></a>
## 08. Production Serving Control Planes & SLO Goodput

- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Core Why Question:** Why does optimizing headline tokens-per-second hide tail-latency collapse and double the real dollar cost per compliant token in production AI factories?
- **Paired MML Theme:** [`mml/08-nvidia-dynamo-and-slo-goodput-economics.md`](../../mml/08-nvidia-dynamo-and-slo-goodput-economics.md)

### 08.1 Goodput vs Raw Throughput

**Research Problem:** Single-engine benchmarks typically report aggregate raw tokens/second, which rewards oversized batches even after user-visible latency breaks SLAs. In Lab 08 at 10 req/s, co-located and disaggregated clusters both report 23,000 raw tok/s, yet co-located serving passes only 48.7% of requests under SLO (4.87 vs 10.0 goodput RPS).

**Solution Approaches:**
- Measure SLO-compliant Goodput: define primary fleet capacity strictly as requests/second (and tokens/second) that satisfy both TTFT and TPOT targets simultaneously.
- Admission control & early rejection: shed or defer excess load once marginal requests push existing traffic past the goodput peak (6.29 RPS peak goodput for co-located vs 12.0 RPS for disaggregated in Lab 08).

**What Still Breaks (Open Gap):** Vendor and academic leaderboards still highlight peak raw tok/s on synthetic fixed-length traces, creating an incentive gap that masks production tail-latency failures.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`, `raw-material/frontier-sources/03-distserve-osdi24.md`, `data/exports/lab-verification-results.json`

### 08.2 TTFT/TPOT Tail Latency SLOs

**Research Problem:** Different applications enforce conflicting latency contracts: interactive chat and voice demand low TTFT and smooth TPOT (e.g., <=250 ms TTFT and <=25 ms TPOT), whereas batch summarization tolerates higher TTFT; mean latency hides P99 stalls caused by queuing, preemption, or prefill-decode interference.

**Solution Approaches:**
- Per-phase SLO decomposition: track P95/P99 TTFT (prefill + queue + KV transfer) and P95/P99 TPOT/ITL (decode step + batch contention) independently so each bottleneck has its own control knob.
- Priority & SLO-aware scheduling: separate latency-critical interactive traffic from background batch jobs and apply aging bounds to prevent starvation under cache-aware reordering.

**What Still Breaks (Open Gap):** Multi-tenant clusters serving heterogeneous SLO tiers on shared GPUs still suffer noisy-neighbor tail spikes when long-output reasoning requests tie up decode memory for minutes.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/auto-ingested/llmsys-30-serving-c4a70ab21cde01fb60068a256c6e163a.txt`, `raw-material/frontier-sources/03-distserve-osdi24.md`, `data/exports/lab-verification-results.json`

### 08.3 NVIDIA Dynamo Disaggregated Orchestration

**Research Problem:** Scaling inference from one node to a multi-node datacenter requires coordinating heterogeneous execution engines (vLLM, SGLang, TensorRT-LLM), distributed KV state, prefill/decode autoscaling, and worker failures.

**Solution Approaches:**
- Modular control plane (NVIDIA Dynamo): place a unified orchestration layer in front of vLLM, SGLang, and TensorRT-LLM with four coordinated components: KV-Cache-Aware Smart Router, dynamic SLA Planner, KV Cache Block Manager (KVBM), and NIXL async transfer library.
- Fault-tolerant multi-node execution: detect worker failures, reroute in-flight requests cleanly, and rebalance KV-cache ownership without halting the entire serving fleet.

**What Still Breaks (Open Gap):** Distributed control planes add operational complexity, state-synchronization overhead, and debugging difficulty that are only justified at multi-node scale—not on small single-node deployments.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/frontier-sources/05-nvidia-dynamo.md`

### 08.4 $/M Good-Token Unit Economics

**Research Problem:** Hardware rental cost ($/GPU-hour) is fixed whether tokens meet SLAs or arrive too late; when tail-latency violations force over-provisioning or waste half of generated tokens, true cost per compliant million tokens doubles.

**Solution Approaches:**
- Price clusters in $/M good tokens: divide cluster $/sec by SLO-compliant good tokens/sec rather than raw tokens/sec (in Lab 08 at 10 req/s, co-located TPOT hits 33.1 ms > 25 ms SLO, inflating true cost from $0.2899/M to $0.5952/M good tokens, and to $1.3182/M at 12 req/s).
- Joint stack co-optimization: combine IO-aware kernels, paged KV sharing, disaggregated xPyD pools, RDMA KV pooling, and elastic autoscaling so every GPU dollar converts into SLO-compliant goodput across diurnal traffic.

**What Still Breaks (Open Gap):** True fleet economics also depend on power/cooling envelopes, hardware depreciation, and rapidly shifting model architectures (dense vs wide-EP MoE vs reasoning models), so optimal hardware-software ratios must be re-evaluated continuously.

**Verified Local Sources:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/frontier-sources/05-nvidia-dynamo.md`, `data/exports/lab-verification-results.json`

---

## Cross-Cutting Synthesis: How the 6 Fundamental Limits Govern the Serving Stack

| Fundamental Limit | Topics Grounded Here | Core Physical / Systems Mechanism |
| :--- | :--- | :--- |
| `waiting_or_movement` | 01 Roofline & Kernels, 03 Continuous Batching & RadixAttention, 05 Distributed KV Pools | Wall-clock latency is set by moving bytes (HBM ↔ SRAM, GPU ↔ DRAM/SSD/RDMA) and slots waiting on stragglers or redundant prefills, not raw FLOPs. |
| `boundary_constraint` | 02 KV-Cache & PagedAttention, 07 MoE & Parallelism | Fixed per-GPU HBM capacity forces virtual paging to stop fragmentation and forces wide Expert Parallelism that hits hot-expert skew and capacity-factor drop walls. |
| `feedback_or_delay` | 04 Prefill–Decode Disaggregation, 06 Speculative Decoding | Serial token dependencies and cross-phase prefill-decode interference create tail-latency feedback loops that break TPOT unless phases are isolated or draft verification breaks serialism. |
| `incentive_or_proxy_gap` | 08 Control Planes & SLO Goodput | Headline raw tok/s hides TTFT/TPOT SLA breaches; pricing clusters in `$/M good tokens` exposes the true cost of tail-latency collapse. |
| `information` & `sample_support` | Cross-cutting (Subtopics 02.4, 06.2, 06.4, 07.2) | Quantization outliers limit low-bit KV compression (`information`), while draft data scaling and live routing statistics govern speculative acceptance and MoE hot-spot prediction (`sample_support`). |

## Epistemic & Scope Boundaries

- **No Unverified Claims:** All empirical multipliers and hardware specs cited above come strictly from the verified local CMU 11-868 lectures (`raw-material/auto-ingested/`), the 6 frontier briefs (`raw-material/frontier-sources/`), and deterministic Zero-GPU labs (`data/exports/lab-verification-results.json`).
- **Draft Gate:** This document remains `review_status: "draft_awaiting_meaning_review"` with `claims_allowed: false` until human Meaning Review completes.
