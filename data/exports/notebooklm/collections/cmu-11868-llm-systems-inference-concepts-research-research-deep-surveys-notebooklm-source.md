# cmu-11868-llm-systems-inference-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-21`) | Files: 8

## Source: `research/deep-surveys/01-gpu-memory-roofline-and-flashattention.md`

# Deep Survey 01: GPU Memory Roofline & IO-Aware FlashAttention

> **Status:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`  
> **Fundamental Limit:** `waiting_or_movement`  
> **Pinned Local Sources:**
> - `raw-material/auto-ingested/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.txt` (SHA-256: `af8380e5f90b09cc...`)
> - `raw-material/auto-ingested/llmsys-03-gpu-programming2-b82b6ffdf554494747d00ce7ac606c3b.txt` (SHA-256: `23bad4bae7087a79...`)
> - `raw-material/auto-ingested/llmsys-04-gpu-acceleration-48ffa5768ba62c54138f0a71ca2b68b8.txt` (SHA-256: `021aebe973c59838...`)
> - `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt` (SHA-256: `f5d8bc4c07b39ca3...`)
> - `raw-material/auto-ingested/2205-14135.txt` (Dao et al., FlashAttention, SHA-256: `755a2c141ddfd61b...`)

---

## 1. First-Principles Hardware Asymmetry: Compute Outpaces Memory Bandwidth

Modern GPUs pack thousands of arithmetic units into Streaming Multiprocessors (SMs) fed by a steep memory hierarchy. From CMU 11-868 Lectures 02–04 (`llmsys-02`, p. 15–19; `llmsys-04`, p. 8, 20):

| GPU | FP16/BF16 Tensor Core | FP8 Tensor Core | HBM Capacity | HBM Bandwidth | Shared Memory / SM | SMs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NVIDIA A100 | 624 TFLOPS | — | 80 GB HBM2e | 2.0 TB/s | 192 KB | 104–108 |
| NVIDIA H100 | 1,979 TFLOPS | 3,958 TFLOPS | 80 GB HBM3 | 3.2–3.35 TB/s | 256 KB | 114–132 |
| NVIDIA B200 | 4,500 TFLOPS | 9,000 TFLOPS | 192 GB HBM3e | 7.7 TB/s | — | — |

Latency and bandwidth separate on-chip memory from off-chip High Bandwidth Memory (HBM) by orders of magnitude:
- **Registers:** ~1 cycle latency (`llmsys-04`, p. 8).
- **On-chip SRAM (Shared Memory / L1):** ~5 cycles latency; ~19 TB/s aggregate bandwidth across 108 SMs on A100, but only ~20 MB total (`2205-14135.txt`, p. 2–3).
- **Global HBM:** ~500 cycles latency; 1.5–2.0 TB/s on A100 (`llmsys-04`, p. 8–9; `2205-14135.txt`, p. 2–3).

### The Roofline & Arithmetic Intensity
Whether a GPU kernel is **memory-bound** or **compute-bound** depends on its **arithmetic intensity** (also called compute-to-global-memory-access ratio in `llmsys-04`, p. 4):

$$\text{Arithmetic Intensity } I = \frac{\text{FLOPs performed}}{\text{Bytes transferred to/from HBM}}, \qquad \text{Attainable FLOP/s} = \min\big(P_{\text{peak}},\; B_{\text{HBM}} \cdot I\big)$$

The hardware **ridge point** is $I_{\text{ridge}} = P_{\text{peak}} / B_{\text{HBM}}$. In `llmsys-04` (p. 6–7), a naive FP32 matrix multiplication kernel on an A100-80G PCIe (19.5 TFLOPS FP32, 156 TFLOPS TF32, 1,935 GB/s HBM) performs 1 multiply + 1 add (2 FLOPs) for every 2 FP32 loads (8 bytes), yielding $I = 0.25\text{ FLOP/B}$. Its attainable speed is $1{,}935\text{ GB/s} \times 0.25 = 483.75\text{ GFLOP/s}$—just **2.48% of peak FP32** and **0.3% of peak TF32**. Tiling $T \times T$ blocks into shared memory reuses each loaded element $T$ times across the thread block (`llmsys-04`, p. 12–18), raising arithmetic intensity by a factor of $T$, while row-major coalesced warp loads exploit 32-byte DRAM bursts (`llmsys-04`, p. 22–24).

---

## 2. Why Standard Attention Is Bottlenecked by HBM Movement

Given $Q, K, V \in \mathbb{R}^{N \times d}$ (sequence length $N$, head dimension $d$, typically $N \in [1\text{K}, 64\text{K}]$, $d \in \{64, 128\}$), standard attention computes (`2205-14135.txt`, p. 4; `llmsys-21`, p. 5–7):

$$S = QK^\top \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = PV \in \mathbb{R}^{N \times d}$$

Standard PyTorch/unfused implementations materialize $S$ and $P$ in slow HBM, perform separate reads/writes for masking, softmax, and dropout, and store $P$ in HBM for the backward pass. This incurs $\Omega(Nd + N^2)$ HBM accesses and $O(N^2)$ HBM memory. Because $N \gg d$, the quadratic $N \times N$ HBM traffic dominates wall-clock runtime—even though softmax and masking perform negligible FLOPs compared to matrix multiplications. Many approximate-attention methods reduce FLOPs without reducing HBM reads/writes and therefore fail to produce wall-clock speedups (`2205-14135.txt`, p. 1).

---

## 3. FlashAttention: Tiling, Online Softmax Rescaling & Recomputation

FlashAttention (`2205-14135.txt`, §3; `llmsys-21`, p. 9–15) computes **exact** attention without ever materializing the $N \times N$ matrices $S$ or $P$ in HBM, using two mechanisms:

1. **Tiling with Online Softmax Rescaling:** S

## Source: `research/deep-surveys/02-kv-cache-and-pagedattention-vllm.md`

# Deep Survey 02: KV Cache Memory Pressure & PagedAttention / vLLM

> **Status:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`  
> **Fundamental Limit:** `boundary_constraint`  
> **Pinned Local Sources:**
> - `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` (Woosuk Kwon, SHA-256: `5af5dfe3e20ec647...`)
> - `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (Lei Li, SHA-256: `73d5b43aa19bb09b...`)
> - `raw-material/auto-ingested/osdi22-yu.txt` (Orca OSDI'22, SHA-256: `b17d631202a9eb63...`)
> - `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md` (Kwon et al., SOSP'23)

---

## 1. The KV-Cache Capacity Wall in Autoregressive Serving

During autoregressive decoding, generating token $t+1$ requires attending to all prior keys and values $(K_{1:t}, V_{1:t})$ at every Transformer layer (`llmsys-22`, p. 18–19; `llmsys-24`, p. 10). Caching these tensors in GPU HBM avoids quadratic recomputation, but creates a massive, dynamically growing memory footprint:

$$\text{KV bytes per token} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot \text{bytes\_per\_elem}$$

- On a typical 13B model, each token consumes roughly **~1 MB** of KV cache, so one full request occupies several gigabytes (`llmsys-24`, p. 11).
- On LLaMA3-70B (80 layers, hidden dimension 8,192), storing KV cache in FP32 uses **2.5 MB/token**, or **20 GB for a single 8K-token request** (`llmsys-22`, p. 20).
- On a 13B model served on an A100-40GB GPU, model weights occupy ~26 GB (65%), leaving only ~12 GB (30%) for the entire batch's KV cache (`llmsys-24`, p. 12).
- **Sparse MoE Amplifies the Wall:** Frontier MoE models activate only a small fraction of experts per token—DeepSeek-V3 has **32× sparsity** (top-8 of 256 experts) and Kimi K2 has **48× sparsity** (top-8 of 384 experts)—meaning each expert sees only $1/32$ to $1/48$ of the batch. Saturating GPU compute requires **32–48× larger batch sizes** than dense models, putting extreme pressure on KV-cache HBM capacity (`llmsys-24`, p. 14).

---

## 2. Why Contiguous Pre-Allocation Wastes 60–80% of KV Space

Early LLM serving systems inherited deep learning's static-shape assumption: when a request arrived, they pre-allocated a contiguous chunk of GPU HBM sized to the request's maximum possible sequence length (`max_seq_len`, e.g., 2,048 tokens) (`llmsys-24`, p. 15). Because a request's actual output length is unknown until `<EOS>` is generated, contiguous allocation suffers three forms of waste:

1. **Reserved-slot waste:** Slots reserved for future tokens remain empty until generated.
2. **Internal fragmentation:** Requests almost always terminate well before `max_seq_len`, stranding the remaining contiguous allocation until completion.
3. **External fragmentation:** Non-uniform request lengths leave unusable gaps between contiguous buffers.

As documented in Kwon's CMU 11-868 lecture (`llmsys-24`, p. 16), prior systems (such as Orca) utilized **only 20–40%** of their allocated KV-cache memory for actual token states, capping the batch size well below what GPU HBM could physically hold.

---

## 3. PagedAttention: Virtual Memory Paging for GPU KV Cache

PagedAttention (Kwon et al., SOSP'23; `llmsys-24`, p. 17–38; `01-vllm-pagedattention-sosp23.md`) applies operating-system virtual memory paging to the attention KV cache:

1. **Fixed-Size KV Blocks:** Each request's logical KV cache is divided into fixed-size blocks (e.g., 4 tokens in the lecture walkthrough, 16 tokens in vLLM production). Physical GPU HBM is partitioned into an identical pool of physical KV blocks.
2. **Block Table Indirection:** A compact single-level block table maps each request's logical block index to a non-contiguous physical block number plus the count of filled token slots (`llmsys-24`, p. 19, 38).
3. **On-Demand Allocation:** Physical blocks are allocated only when the current last block fills up (`llmsys-24`, p. 22–26). This eliminates external fragmentation completely and bounds internal fragmentation strictly to `< block_size` tokens on the final block (e.g., `< 16` tokens out of ~1,000, or <4% waste; `llmsys-24`, p. 27).
4. **Custom Fused PagedAttention Kernel:** Rather than gathering non-contiguous blocks into a contiguous buffer, the custom GPU kernel fetches physical blocks on the fly via the block table (composable with FlashAttention). This adds only **5–10% kernel lat

## Source: `research/deep-surveys/03-continuous-batching-and-radixattention.md`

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
3. **LRU Leaf Eviction:** Finished requests release their references without imme

## Source: `research/deep-surveys/04-prefill-decode-disaggregation-distserve.md`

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
- **DistServe OSDI'24 (`03-distserve-osdi24.md`, arXiv:2401.09670):** Serves up to **7.4× more requests** or **12.6× tighter SLOs** while keeping **>90% of requests** 

## Source: `research/deep-surveys/05-distributed-kv-pools-mooncake-lmcache.md`

# Deep Survey 05: Distributed KV Cache Pools — Mooncake and LMCache

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `05-distributed-kv-pools-mooncake-lmcache`  
> **Fundamental Limit:** `waiting_or_movement`  
> **Verification Lab:** `labs/lab05_distributed_kv_mooncake_lmcache.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (Mooncake / KTransformers) | `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt` | `88d6c0c07ba2a0001dabda9d676fb72b108c7e69124b0108e5c69b5637ec9d49` | `selected_sections_read` (Pages 1–67 of 70) |
| Primary (LMCache / CacheBlend / CacheGen) | `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt` | `f4d046f4ffa95360318e41fdefcddef194d553eeee51bf416d900c0bbca9d1af` | `selected_sections_read` (Pages 1–49 of 51) |

## 2. Executive Thesis

Long-context prompts, multi-turn chat, and agentic workflows generate more key-value (KV) state than local GPU HBM can retain. As reported in `llmsys-27-lmcache` (Page 8), a single MI300X GPU running DeepSeek-R1 FP16 generates `86,400 s/day × 2,625 tok/s × ~68.6 KB/tok ≈ 15 TB` of KV cache per day, while `llmsys-28-mooncake` (Pages 16–17) notes that reusable KV caches across clusters reach hundreds of TB to petabytes (`PB`). Because each token's KV state costs `2 × layers × hidden_dim` (tens of KB per token), keeping KV caches solely inside single-node VRAM forces repeated `O(M^2)` prefill recomputation whenever prefixes are evicted or requests land on a different worker.

**Mooncake** (Moonshot AI + Tsinghua `KVCache.AI`, USENIX FAST 2025 Best Paper) and **LMCache** (Junchen Jiang et al.) elevate the KV cache from an ephemeral per-GPU tensor buffer into a **distributed, multi-tier AI-native memory abstraction** spanning GPU VRAM, CPU DRAM, local SSD, and remote storage over high-bandwidth RDMA. The governing physical bottleneck is **`waiting_or_movement`**: storing KV state across cheap memory tiers only beats recomputing prefill if the transfer latency (network/PCIe bandwidth, zero-copy paths, compression) stays smaller than the GPU prefill compute time saved.

## 3. First-Principles Mechanism & Architecture

### 3.1 Why KV Reuse Replaces Compute with Data Movement
In Transformer prefill over `M` tokens (`llmsys-27-lmcache`, Page 5), computing Q-K-V projections and attention scales as `O(M^2)`. When `N` prefix tokens are reused and only `s` new tokens arrive, loading the cached `N` tokens' K and V tensors reduces the work to `O(M·s)` for the new query tokens. Thus, KV caching trades **redundant GPU FLOPs** for **storage capacity and memory/network movement**.

### 3.2 Mooncake: KVCache-Centric Disaggregated Architecture
From `llmsys-28-mooncake` (Pages 11, 16–27):
- **Heterogeneous Hardware Alignment (Pages 6, 9, 36):** High-FLOPS GPUs (e.g., H800) excel at compute-heavy prefill (`TFLOPS/$`), high-bandwidth VRAM GPUs (e.g., H20) excel at decode (`Bandwidth/$`), while server CPU DRAM (e.g., Xeon SPR + 8×DDR5-4800) offers drastically lower `$/GB` for storing large KV caches (`Capacity/$`).
- **KVCache-Centric Conductor & Three Pools (Page 11):** Separates **Prefill Pool**, **Decoding Pool**, and **Distributed KVCache Pool** (CPU/DRAM/SSD across nodes) coordinated by a cache-aware prefill scheduler, KV balance scheduler, and load-balanced decoding scheduler.
- **Mooncake Store & Transfer Engine (Pages 18–19, 24–27):** Engine-independent pooled memory store with **end-to-end zero-copy** Put/Get APIs, topology-aware path selection, and **multi-NIC RDMA pooling** (RoCE / GPUDirect RDMA). Dynamic store nodes can be added/removed with `<80s` startup for 500 GB memory and 8 RDMA NICs (Page 26).

### 3.3 LMCache: Decoupled KV Service, Zero-Copy Sharing, Blending & Compression
From `llmsys-27-lmcache` (Pages 17–38, 40, 44–46):
- **Separated KV Cache Service (`LMCacheMP`, Pages 32–33, 36):** Running KV management inside each vLLM/SGLang worker process causes extra copies (`GPU A -> Local CPU A -> Remote pool -> Local CPU B -> GPU B`, 2 extra copies) and interferes with inference loops. Separating LMCache into a dedicated process with a shared CPU pool enables **zero-copy CPU sharing** (`GPU A -> LMCache CPU -> GPU B`, 0 extra copies).
- **Non-Prefix Reuse via CacheBlend (ACM EuroSys 2025, Pages 18–24):** Prefix caching fails when RAG retrieves document chunks in varying orders

## Source: `research/deep-surveys/06-speculative-decoding-and-draft-verification.md`

# Deep Survey 06: Speculative Decoding and Draft Verification

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `06-speculative-decoding-and-draft-verification`  
> **Fundamental Limit:** `feedback_or_delay`  
> **Verification Lab:** `labs/lab06_speculative_decoding_verification.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (Decoding, Speculative Decoding, EAGLE) | `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt` | `c97fc01286e4c3a05332fb378cb71c86f059d6405e786c919e9cb0da93b27d6e` | `complete_source_read` (Pages 1–54 of 54) |
| Supporting (Autoregressive Decode Memory-Bound Context) | `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` | `1252b2cc96dadab0430db0b19d6c1ebbf6c96b987c6d12da75be13204c9f048e` | `complete_source_read` (Pages 17, 22) |

## 2. Executive Thesis

Autoregressive LLM decoding is bottlenecked by a **sequential feedback dependency**: each output token `x_{n+t+1}` depends on the previous token `x_{n+t}` (`llmsys-26-dynamo`, Page 17; `llmsys-09-decoding`, Page 20). Generating `N` tokens requires `N` serial forward passes of the full target model, where each pass streams the entire model weight matrix from GPU HBM as a memory-bound matrix-vector product (`GEMV`, `llmsys-26-dynamo`, Page 22), taking up to hundreds of milliseconds per token (`llmsys-09-decoding`, Page 20).

**Speculative decoding** breaks this **`feedback_or_delay`** bottleneck by decoupling *token guessing* from *token verification*. A fast, lightweight **draft model** proposes `N` candidate tokens (`y_{1:k}`) sequentially at low cost, and the large **target model** evaluates all `N` candidate tokens in **a single parallel forward pass** using causal attention (`llmsys-09-decoding`, Pages 22–37). **EAGLE** pushes this further by predicting the target LLM's **final-layer hidden features** rather than raw tokens—reusing the target model's own embedding table and LM head—and verifying branching candidate trees in one pass via a **tree attention mask** (`llmsys-09-decoding`, Pages 44–51).

## 3. First-Principles Mechanism & Architecture

### 3.1 Why Verification Is Faster Than Generation
From `llmsys-09-decoding` (Pages 35–37):
- **Standard Autoregressive Generation:** Producing `N` tokens requires `N` sequential forward passes through the target model. Because each pass processes only 1 token per sequence, GPU arithmetic units sit underutilized while waiting on memory reads of the model weights.
- **Parallel Verification:** Given a drafted sequence `y_1, ..., y_N`, causal attention computes the target model's conditional likelihood `f_target(· | x, y_{1:i-1})` for **all `N` positions simultaneously in one forward pass**. Because the GPU weights are loaded once and amortized across `N` tokens, validating `N` tokens takes nearly the same wall-clock time as generating 1 token in the memory-bound regime.

### 3.2 Draft-Verify-Fallback Loop and Quality Preservation
From `llmsys-09-decoding` (Pages 22–38, 41–42):
1. **Drafting:** The small draft model generates `N` draft tokens autoregressively: `y_{1:k} ~ f_draft(· | x)` (common choices: `N = 4` or `N = 8`, Page 41).
2. **Parallel Validation:** The target model runs one forward pass over `x` concatenated with `y_{1:k}`, computing `f_target(· | x, y_{1:i-1})` for each position `i`.
3. **Acceptance Criterion:** In the lecture's Top-K validation formulation (Pages 31–32, 38), a draft token `y_i` is accepted if `y_i ∈ TopK(f_target(· | x, y_{1:i-1}))` (and in standard lossless speculative sampling, via rejection sampling matching the exact target distribution).
4. **Fallback on Rejection:** At the first rejected token, all subsequent draft tokens are discarded and the target model emits the corrected token from the last accepted position (`Pages 33–34`).

### 3.3 The `N` (Draft Length) and Alignment Tradeoff
From `llmsys-09-decoding` (Pages 41–42):
- **Pros of larger `N`:** Higher theoretical maximum tokens accepted per target verification pass.
- **Cons of larger `N`:** Higher probability of encountering a rejection (wasting drafted work), higher cost of a rejection, more softmax computations over the vocabulary (potential memory bottleneck), and longer stall intervals for real-time interactive chat.
- **Draft-Target Alignment:** Speedup depends critically on low rejection rates. Pairing models from the 

## Source: `research/deep-surveys/07-moe-routing-and-tensor-expert-parallelism.md`

# Deep Survey 07: MoE Routing and Tensor-Expert Parallelism

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `07-moe-routing-and-tensor-expert-parallelism`  
> **Fundamental Limit:** `boundary_constraint`  
> **Verification Lab:** `labs/lab07_moe_routing_expert_parallelism.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (MoE Architecture, Expert Parallelism, DeepSeek-V3 MoE) | `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt` | `36006d410323c0d3a5c7575a005cb1d966e161bf2488b4c440c0a39da590e051eb` | `complete_source_read` (Pages 1–38 of 38) |
| Primary (Tensor Parallelism & Pipeline Parallelism Boundaries) | `raw-material/auto-ingested/llmsys-16-model-parallel-83b41612547620ee0e172caa1ee448ed.txt` | `c56144f6a08d8c22b93aa0adf506c2ea42860b7cfd1543569d8e9e1576547f3a` | `complete_source_read` (Pages 1–36 of 36) |

## 2. Executive Thesis

Dense LLM scaling runs into two coupled physical limits: single-GPU memory capacity cannot hold hundreds of billions of parameters (`llmsys-16-model-parallel`, Page 3), and activating every weight for every token makes compute grow linearly with total parameter count (`llmsys-17-moe`, Pages 3–4). **Sparse Mixture-of-Experts (MoE)** decouples model capacity from per-token FLOPs by replacing each dense Feed-Forward Network (FFN) with `M` smaller expert FFNs and a learned router that activates only the top-`k` experts per token (`llmsys-17-moe`, Pages 5–8).

However, executing MoE across a GPU cluster shifts the primary bottleneck to a **`boundary_constraint`**: splitting experts across devices (**Expert Parallelism**, GShard) and splitting shared attention/dense projections inside a node (**Tensor Parallelism**) forces synchronous **all-to-all dispatch/combine** collectives across device boundaries. Because every rank must wait at the synchronization barrier until the single most overloaded expert finishes, **routing imbalance creates straggler latency**, while crossing node boundaries inflates all-to-all communication latency linearly with device count (`llmsys-17-moe`, Pages 15–16, 19, 24, 30).

## 3. First-Principles Mechanism & Architecture

### 3.1 Model Parallelism Topology Boundaries (`llmsys-16-model-parallel`)
- **Tensor Parallelism (TP, Pages 26–31, 33):** Splits matrix multiplications across GPUs—column-parallel first FFN projection `A = [A_1, A_2]` paired with row-parallel second projection `B = [B_1; B_2]` avoids an intermediate all-reduce (`Z = Y_1 B_1 + Y_2 B_2`), and Self-Attention splits cleanly across heads. Because TP still requires frequent collective synchronization (`all-reduce` / `all-gather`), **Takeaway #1 (Page 33)** establishes a strict topology boundary: use TP **within a single `g`-GPU server node** (over fast NVLink/NVSwitch), and use Pipeline Parallelism (PP) or other sharding across servers.
- **Pipeline Parallelism (PP, Pages 5–17):** Splits layers across devices; naive PP leaves `K-1` of `K` devices idle. GPipe micro-batching reduces bubble overhead to `O((K-1) / (M + K - 1))` (negligible when `M > 4K`, Page 11), and PipeDream-Flush 1F1B cuts peak in-flight activation memory in half (e.g., at most 4 vs. 8 micro-batches, Page 16).

### 3.2 Sparse MoE Architecture & DeepSeek-V3 Specialization (`llmsys-17-moe`)
- **Switch Transformer & Top-k Routing (Pages 5–7):** Replaces the FFN with multiple expert FFNs and a gating network `G` that routes each token to top-1 (Switch) or top-`k` experts. In Mixtral 8×7B, total parameters are `47B` rather than `56B` because attention and embeddings are shared across experts (`Page 10`).
- **Shared + Fine-Grained Routed Experts (Pages 8, 28–29):** Introduced in DeepSpeed-MoE and refined in DeepSeek-MoE / DeepSeek-V3 (`670B` total parameters): every token always passes through **shared expert(s)** capturing common knowledge plus top-`k` **fine-grained routed experts** capturing token-specific specialization.
- **DeepSeek-V3 MoE Verified Configuration (`llmsys-17-moe`, Page 29):**
  - `vocab = 129,280`, `dimension = 7,168`, `num_layer = 61` (`3` lowest dense layers, remainder MoE), `num_head = 128`
  - `dim_ffn = 18,432`, `moe_dim = 2,048`
  - `num_shared_experts = 1`, `num_routed_experts = 256`, `num_activated_experts = 8`
  - `num_expert_group = 8`, `num_limited_group = 4` (constraining each token's routed experts to at most 4 of 8 groups to bound cross-node communication fan-out).

##

## Source: `research/deep-surveys/08-nvidia-dynamo-and-slo-goodput-economics.md`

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
2. **KV-Aware Routing (Page 37):** Instead of round-robin or load-only routing, the router tracks per-worker KV cache metadata and load, directing requests to workers that already hold matc
