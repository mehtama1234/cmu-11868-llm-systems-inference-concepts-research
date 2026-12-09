# CMU 11-868 LLM Systems (Spring 2026): Unified Themes & 3-Lens Frontier Survey

> **Status:** `review_status: draft_awaiting_meaning_review` · `claims_allowed: false`  
> **Course Source:** CMU 11-868 LLM Systems (Spring 2026, Lei Li & guest lecturers) — 35 SHA-256 pinned local sources in `raw-material/auto-ingested/` + 6 verified primary frontier briefs in `raw-material/frontier-sources/`.

This survey organizes the full CMU 11-868 curriculum and 2023–2026 frontier serving literature into **8 thematic pillars** (Wave 1: Pillars 01–04; Wave 2: Pillars 05–08). Every pillar separates first-principles theory (**Academia**), frontier systems recipes (**Industrial Lab**), deployment reality (**Industry**), an explicit **Gap Diagnosis**, and the single **Fundamental Limit** that governs the bottleneck.

---

## Pillar Index (8 Themes Across Two Waves)

| Wave | # | Slug | Fundamental Limit | Core Course Anchors |
| :--- | :-: | :--- | :--- | :--- |
| Wave 1 | 01 | `01-gpu-memory-roofline-and-flashattention` | `waiting_or_movement` | `llmsys-02..04`, `llmsys-21-flashattention*`, `2205-14135.txt` |
| Wave 1 | 02 | `02-kv-cache-and-pagedattention-vllm` | `boundary_constraint` | `llmsys-24-vllm*`, `osdi22-yu.txt`, `01-vllm-pagedattention-sosp23.md` |
| Wave 1 | 03 | `03-continuous-batching-and-radixattention` | `waiting_or_movement` | `llmsys-22-llm-serving*`, `osdi22-yu.txt`, `02-sglang-radixattention-neurips24.md` |
| Wave 1 | 04 | `04-prefill-decode-disaggregation-distserve` | `feedback_or_delay` | `llmsys-29-disaggregating*`, `03-distserve-osdi24.md`, `05-nvidia-dynamo.md` |
| Wave 2 | 05 | `05-distributed-kv-pools-mooncake-lmcache` | `waiting_or_movement` | `llmsys-27-lmcache*`, `llmsys-28-mooncake*`, `04-mooncake-fast25.md` |
| Wave 2 | 06 | `06-speculative-decoding-and-draft-verification` | `feedback_or_delay` | `llmsys-09-decoding*`, `llmsys-22*`, `llmsys-24*`, `06-eagle3-speculators.md` |
| Wave 2 | 07 | `07-moe-routing-and-tensor-expert-parallelism` | `boundary_constraint` | `llmsys-14..18`, `llmsys-19..20`, `1910-02054.txt`, `2201-05596.txt` |
| Wave 2 | 08 | `08-nvidia-dynamo-and-slo-goodput-economics` | `incentive_or_proxy_gap` | `llmsys-26-dynamo*`, `llmsys-30-serving*`, `05-nvidia-dynamo.md` |

---

## Wave 1 (Themes 01–04)

### 01. GPU Memory Roofline & IO-Aware FlashAttention (`01-gpu-memory-roofline-and-flashattention`)
- **Fundamental Limit:** `waiting_or_movement`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.txt` (p. 15–19), `raw-material/auto-ingested/llmsys-03-gpu-programming2-b82b6ffdf554494747d00ce7ac606c3b.txt` (p. 15–18), `raw-material/auto-ingested/llmsys-04-gpu-acceleration-48ffa5768ba62c54138f0a71ca2b68b8.txt` (p. 4–24), `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt` (p. 5–26), `raw-material/auto-ingested/2205-14135.txt` (p. 1–5).
- **Academia Signal:** Arithmetic intensity (FLOPs per byte moved from global HBM) determines whether a kernel sits on the memory-bandwidth slope or the compute ceiling. Naive FP32 matmul on A100-80G PCIe (1,935 GB/s, 19.5 TFLOPS FP32) achieves only 0.25 FLOP/B = 483.75 GFLOP/s (2.48% of peak FP32, 0.3% of peak TF32; `llmsys-04`, p. 6–7). Dao et al. (`2205-14135.txt`, p. 2) prove that exact attention with tiling + online softmax rescaling reduces HBM IO from $\Omega(Nd + N^2)$ to $O(N^2 d^2 M^{-1})$ and matches the IO lower bound across SRAM sizes $M$.
- **Industrial Lab Signal:** As GPU Tensor Core FLOPs outpace HBM bandwidth (A100 624 TFLOPS / 2 TB/s -> H100 1,979 TFLOPS / 3.2–3.35 TB/s -> B200 4,500 TFLOPS / 7.7 TB/s in FP16/BF16; `llmsys-02`, p. 15), FlashAttention-2 drops from 70% utilization on A100 to 35–40% on H100 (`llmsys-21`, p. 17). FlashAttention-3 introduces asynchronous Hopper WGMMA and TMA instructions, inter-warpgroup pingpong scheduling (580 -> 640 TFLOPS), 2-stage intra-warpgroup GEMM/softmax overlap (640 -> 670 TFLOPS), persistent kernels (670 -> 700 TFLOPS), and FP8 Hadamard incoherent processing (`llmsys-21`, p. 18–26).
- **Industry Production Signal:** In serving, decode attention ($N_q = 1$) remains severely memory-bandwidth-bound even with fused kernels, while Special Function Units (`MUFU.EX2` for softmax) consume 50% of WGMMA cycles on H100 and tie WGMMA cycles on FP8/Blackwell (`llmsys-21`, p. 20). Furthermore, custom kernels break portability across hardware generations and require hand-tuned persistent scheduling and load balancing for causal masks.
- **Gap Diagnosis:** Textbooks and high-level ML benchmarks focus on FLOP reduction (driving many approximate-attention papers that fail to run faster in wall-clock time), whereas real wall-clock speed is governed by HBM byte movement, on-chip SRAM capacity, and async hardware pipelines.

---

### 02. KV Cache Memory Pressure & PagedAttention / vLLM (`02-kv-cache-and-pagedattention-vllm`)
- **Fundamental Limit:** `boundary_constraint`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` (p. 10–60), `raw-material/auto-ingested/osdi22-yu.txt`, `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md`.
- **Academia Signal:** Autoregressive decoding caches per-layer K and V tensors to avoid $O(N^2)$ recomputation, consuming ~1 MB/token (or 2.5 MB/token in FP32 for LLaMA3-70B -> 20 GB at 8K context; `llmsys-22`, p. 20; `llmsys-24`, p. 11). Pre-allocating contiguous HBM up to `max_seq_len` leaves only 20–40% of KV space holding real tokens due to internal and external fragmentation (`llmsys-24`, p. 15–16). OS-inspired paging (PagedAttention, SOSP'23) maps fixed-size logical KV blocks to non-contiguous physical blocks via a block table, eliminating external fragmentation and bounding internal waste to `< block_size` tokens per sequence.
- **Industrial Lab Signal:** PagedAttention unlocks Copy-on-Write KV sharing across parallel sampling and beam search (up to 3.5× throughput at beam width 6 on OPT-13B/Alpaca; `llmsys-24`, p. 40) and becomes even more critical for sparse MoE models (DeepSeek-V3 32× sparsity, Kimi K2 48× sparsity), which require 32–48× larger batch sizes to saturate expert compute (`llmsys-24`, p. 14).
- **Industry Production Signal:** Once KV fragmentation is eliminated and step times drop to 5–10 ms (100–200 tok/s), host-side Python scheduling becomes the new bottleneck: 1 ms of CPU overhead cuts throughput by 20% (`llmsys-24`, p. 49). Production vLLM responds with asynchronous one-step-ahead scheduling, Rust API servers, GPU-native Triton input preparation, and Piecewise CUDA Graphs (`llmsys-24`, p. 50–60).
- **Gap Diagnosis:** Treating GPU HBM as a flat static tensor buffer assumes fixed shapes from training, colliding with variable-length online serving. Even after fixing GPU memory fragmentation with paging, the hard capacity wall still forces preemption (swapping vs. recomputation) under burst traffic and exposes host CPU launch latency.

---

### 03. Continuous Batching, Prefix Sharing & RadixAttention (`03-continuous-batching-and-radixattention`)
- **Fundamental Limit:** `waiting_or_movement`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/osdi22-yu.txt` (p. 1–4), `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (p. 9–45), `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md`.
- **Academia Signal:** Request-level static batching forces short completions to wait for the longest sequence in a batch and blocks newly arrived requests from entering. Orca (OSDI'22; `osdi22-yu.txt`) introduces **iteration-level scheduling** (adding/evicting requests after every single token step) plus **selective batching** (batching parameter-heavy linear/MLP/norm ops while running variable-length attention per request), delivering 36.9× throughput at equal latency on GPT-3 175B vs. FasterTransformer. SGLang's **RadixAttention** (NeurIPS'24) retains finished KV blocks in a CPU-managed radix tree with LRU eviction to skip redundant prefill movement and compute.
- **Industrial Lab Signal:** Multi-turn chat, coding/tool agents, and shared-document RAG share massive prompt prefixes across turns and users. SGLang combines longest-prefix-first request reordering, multi-replica cache-aware load balancing (raising cache hit rate from 20% to 75% and throughput from 82,665 to 158,596 tokens/s; `llmsys-22`, p. 38), and overlapped zero-overhead CPU/GPU scheduling (1.3× speedup over blocking baseline; `llmsys-22`, p. 41–43).
- **Industry Production Signal:** Modern serving engines converge on continuous batching + automatic prefix caching (radix tree in SGLang, content-addressed block hashing in vLLM). However, cache-aware reordering risks starving unique-prefix requests if unbounded, and single-GPU prefix caches thrash when concurrent sessions exceed HBM capacity.
- **Gap Diagnosis:** Naive scheduling treats each HTTP request as an isolated stateless job, wasting GPU cycles waiting on stragglers and repeatedly recomputing identical system prompts and chat histories. Yet aggressively optimizing for cache hit rate trades off fairness and creates load imbalance across replicas if popular prefixes hot-spot a single worker.

---

### 04. Prefill-Decode Disaggregation & Goodput Optimization (`04-prefill-decode-disaggregation-distserve`)
- **Fundamental Limit:** `feedback_or_delay`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt` (p. 30–68), `raw-material/frontier-sources/03-distserve-osdi24.md`, `raw-material/frontier-sources/05-nvidia-dynamo.md`.
- **Academia Signal:** LLM serving has dual phase-specific SLOs: **TTFT** (Time to First Token, compute-bound prefill) and **TPOT** (Time Per Output Token, memory-bandwidth-bound decode). DistServe (OSDI'24) proves that colocating prefill and decode on the same GPU via continuous batching causes bidirectional latency interference and couples both phases to one parallelism plan, yielding high raw throughput with low **goodput** (requests/s meeting both SLOs; `llmsys-29`, p. 31–44). Disaggregating prefill and decode onto separate GPU pools with bandwidth-aware placement (`xPyD`) achieves 2.0–4.48× per-GPU goodput over vanilla vLLM (`llmsys-29`, p. 56) and up to 7.4× more requests or 12.6× tighter SLOs at >90% attainment (arXiv:2401.09670).
- **Industrial Lab Signal:** Large-scale production stacks (ByteDance, Google, DeepSeek-V3, NVIDIA Dynamo) adopt disaggregation so prefill and decode use completely different parallelism configurations (e.g., DeepSeek-V3 uses 4 TP/SP + 8 DP + 32 EP for prefill vs. 4 TP/SP + DP80 + EP320 for decode; `llmsys-29`, p. 66), backed by high-speed KV transfer libraries (NIXL over NVLink/InfiniBand).
- **Industry Production Signal:** Disaggregation introduces two new operational burdens: duplicating model weights across prefill and decode pools, and transferring KV caches between pools before decode can start. On small clusters (1–2 GPUs) or short-prompt traffic, colocation with chunked prefill can match or beat disaggregation; static `xPyD` ratios also strand GPUs when traffic shifts between long-prompt RAG and long-output reasoning.
- **Gap Diagnosis:** Optimizing aggregate tokens/second hides tail-latency collapse where one long prompt stalls every concurrent user's token stream. Disaggregation removes cross-phase interference, but shifts the bottleneck to interconnect bandwidth, dynamic `xPyD` autoscaling, and KV-cache routing coordination.

---

## Wave 2 (Themes 05–08)

### 05. Distributed KV Pools: Mooncake & LMCache (`05-distributed-kv-pools-mooncake-lmcache`)
- **Fundamental Limit:** `waiting_or_movement`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`, `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt`, `raw-material/frontier-sources/04-mooncake-fast25.md`, `raw-material/frontier-sources/05-nvidia-dynamo.md`.
- **Academia Signal:** Treating KV cache as a first-class distributed memory abstraction (LMCache / CacheGen) enables cross-request streaming, lossy/lossless KV compression, and non-prefix KV blending across GPU HBM, host DRAM, NVMe SSD, and remote network storage (`llmsys-27`, p. 1–3; `llmsys-29`, p. 65).
- **Industrial Lab Signal:** Mooncake (FAST'25 Best Paper, serving Moonshot AI's Kimi with 2M-character contexts) pools underutilized CPU, DRAM, SSD, and RDMA across GPU servers into a disaggregated KV-cache store governed by a global `Conductor` and prediction-based early rejection under overload, delivering up to 525% higher simulated throughput under SLOs and 75% more real Kimi requests (`04-mooncake-fast25.md`).
- **Industry Production Signal:** Offloading KV cache to DRAM/SSD/RDMA only wins when remote fetch time is strictly faster than local prefill recomputation; without RDMA or high prefix hit rates, PCIe/network transfer overhead erases the benefit.
- **Gap Diagnosis:** GPU HBM is far too small to hold multi-turn or multi-document KV state at datacenter scale, yet offloading blindly across slow interconnects turns a compute problem back into a data-movement bottleneck.

---

### 06. Speculative Decoding & Draft Verification (`06-speculative-decoding-and-draft-verification`)
- **Fundamental Limit:** `feedback_or_delay`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt`, `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (p. 45), `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` (p. 54), `raw-material/frontier-sources/06-eagle3-speculators.md`.
- **Academia Signal:** Autoregressive decoding has a strict serial data dependency (token $t+1$ requires token $t$). Lossless speculative sampling breaks this serial delay by drafting multiple candidate tokens cheaply and verifying them in one parallel target-model forward pass, preserving the exact target distribution. Compiled finite-state automata (XGrammar) similarly enforce JSON/code schemas without stalling the decode loop.
- **Industrial Lab Signal:** EAGLE-3 (`arXiv:2503.01840`) abandons feature-prediction loss for direct token prediction with multi-layer feature fusion and training-time test, unlocking a data scaling law for draft models: up to 6.5× batch-1 speedup (1.4× over EAGLE-2) and 1.38× throughput at batch size 64 in SGLang.
- **Industry Production Signal:** Speculative decoding exploits idle Tensor Core FLOPs during memory-bound low-batch decode, but degrades at very high batch sizes when verification competes for compute, and requires GPU-native rejection sampling to avoid breaking asynchronous CPU scheduling (`llmsys-24`, p. 54).
- **Gap Diagnosis:** Serial token-by-token generation leaves modern Tensor Cores starved at small batch sizes, yet naive speculative or constrained decoding adds host synchronization and wasted verification FLOPs when acceptance rates drop or batch sizes saturate compute.

---

### 07. MoE Routing & Tensor/Expert Parallelism (`07-moe-routing-and-tensor-expert-parallelism`)
- **Fundamental Limit:** `boundary_constraint`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-14-distributed-training-b27c3d1dc185e680c6f5cc924e9ec9d7.txt`, `raw-material/auto-ingested/llmsys-15-ddp-165dbe3873fac21eb8b339e64bcfee28.txt`, `raw-material/auto-ingested/llmsys-16-model-parallel-83b41612547620ee0e172caa1ee448ed.txt`, `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`, `raw-material/auto-ingested/llmsys-18-zero-20eb6c8d8c1e7092e1b922abf03d8cdd.txt`, `raw-material/auto-ingested/llmsys-19-quantization-da7a2abad092c802b03672ce1cc7bee9.txt`, `raw-material/auto-ingested/llmsys-20-quantization2-ba573d7e5d82e68027bbd3a92c3cd819.txt`, `raw-material/auto-ingested/1910-02054.txt`, `raw-material/auto-ingested/2201-05596.txt`.
- **Academia Signal:** Single-GPU memory capacity (80–192 GB HBM) cannot hold frontier dense/MoE weights plus optimizer/KV state. ZeRO (`1910-02054.txt`, `llmsys-18`) partitions optimizer states, gradients, and parameters across data-parallel workers; Tensor Parallelism (TP), Pipeline Parallelism (PP), Sequence Parallelism (SP), Expert Parallelism (EP; `llmsys-16`, `llmsys-17`), and low-bit quantization (GPTQ, `llmsys-19..20`) trade memory capacity for collective communication or precision headroom.
- **Industrial Lab Signal:** Frontier models (DeepSeek-V3: 671B total params, top-8 of 256 experts; Kimi K2: top-8 of 384 experts; `llmsys-24`, p. 14; `llmsys-19`, p. 3) rely on sparse MoE with massive Expert Parallelism (e.g., EP320 for decode with redundant experts for hot-spot balancing; `llmsys-29`, p. 66) and specialized All-to-All communication kernels (DeepEP; `llmsys-22`, p. 45).
- **Industry Production Signal:** Communication fabrics (NVLink 112.5+ GB/s intra-node vs. PCIe/Ethernet inter-node; `llmsys-02`, p. 11) and MoE routing skew create stragglers where one overloaded expert stalls an entire synchronous All-to-All step; fault tolerance at datacenter scale further complicates wide-EP deployments (`llmsys-26`, p. 3).
- **Gap Diagnosis:** Parameter-count scaling via sparse MoE decouples FLOPs from total weights, but forces very large decode batch sizes (32–48× larger than dense models) and wide cross-node collectives, turning single-GPU memory limits into cluster-wide communication and load-balance limits.

---

### 08. NVIDIA Dynamo & SLO Goodput Economics (`08-nvidia-dynamo-and-slo-goodput-economics`)
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Course / First-Principles Anchor:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`, `raw-material/auto-ingested/llmsys-30-serving-c4a70ab21cde01fb60068a256c6e163a.txt`, `raw-material/frontier-sources/05-nvidia-dynamo.md`.
- **Academia Signal:** Serving benchmarks that report only aggregate tokens/second create a proxy gap against actual user-perceived service quality (TTFT/ITL/TPOT SLO attainment) and datacenter cost-per-goodput-token.
- **Industrial Lab Signal:** NVIDIA Dynamo (`05-nvidia-dynamo.md`, `llmsys-26`, p. 3) orchestrates vLLM, SGLang, and TensorRT-LLM at datacenter scale with a KV-Cache-Aware Smart Router, dynamic Planner (scaling prefill vs. decode pools), KV Cache Block Manager, and NIXL transfer library.
- **Industry Production Signal:** Real-world AI factories face shifting diurnal traffic, heterogeneous workloads (short chat vs. long-output reasoning), worker faults, and vendor-benchmark gaps; static provisioning either wastes expensive GPU fleet capacity or violates tail-latency SLAs during bursts.
- **Gap Diagnosis:** Optimizing single-engine peak throughput benchmarks diverges from multi-node fleet economics, where KV-aware routing, dynamic pool rebalancing, fault tolerance, and SLO-compliant goodput per dollar determine production viability.
