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
- **Non-Prefix Reuse via CacheBlend (ACM EuroSys 2025, Pages 18–24):** Prefix caching fails when RAG retrieves document chunks in varying orders because concatenating independently computed KV caches omits cross-attention between `Chunk 1` and `Chunk 2`. CacheBlend selectively recomputes KV tensors for only a small fraction of tokens per layer to recover cross-attention, achieving **2–4× faster prefill** for RAG queries without degrading F1 quality (Page 20, 23).
- **In-Line KV Compression via CacheGen (ACM SIGCOMM 2024, Pages 26–29):** Treats the 3D KV tensor like video frames—applying adaptive per-layer/head quantization, delta encoding across neighboring tokens, and GPU-parallel arithmetic coding—to achieve **3–10× size compression** and **2–8× faster KV transfer** over constrained links.
- **The Narrow-Waist Interface Bottleneck (Pages 44–46):** Because the OpenAI API exposes only raw input/output tokens (no application hints on reuse lifetime or TTL), inference backends lack semantic context about which KV blocks to pin vs. evict—analogous to IPv4 ossification.

## 4. Verified Quantitative Evidence (From Local Sources)

| System / Study | Verified Metric | Exact Slide Citation |
| --- | --- | --- |
| DeepSeek-R1 FP16 KV generation | `~68.6 KB/token`, `15 TB/day` on 1×MI300X (`2,625 tok/s`) | `llmsys-27-lmcache`, Page 8 |
| Tier-2 KV storage economics | Break-even cache hit rate `1.06%` (`$2/GPU/hr` 8-GPU node vs `$0.15/hr` 1 TB tier-2); 10% hit rate saves `~$29M` net (`$33M` compute saved minus `$4M` storage) over 3 years on 1,000 nodes | `llmsys-27-lmcache`, Page 9 |
| CacheBlend (2WikiMQA, Llama-70B, 2×A40) | `3×` faster TTFT vs full KV recompute (`2–4×` range across RAG queries) while preserving F1 score | `llmsys-27-lmcache`, Pages 20, 23 |
| CacheGen (SIGCOMM '24) | `3–10×` KV compression ratio; `2–8×` faster KV transfer | `llmsys-27-lmcache`, Page 29 |
| LMCache DP-EP Benchmark (Qwen3-235B-A22B-FP8, 4×MI300, 380 users) | Mean TTFT `0.33s` vs `0.80s` (`2.4×` better); p99 TTFT `0.52s` vs `1.58s`; mean decode `14.93` vs `6.56 tok/s` (`2.27×`) | `llmsys-27-lmcache`, Page 37 |
| LMCache CPU+Disk Offload (Llama-3.1-70B, 1×MI300X, 19 users) | Mean TTFT `0.15s` vs `1.63s` (`10.8×` better); p99 TTFT `0.24s` vs `1.85s`; mean decode `25.59` vs `11.64 tok/s` (`2.19×`) | `llmsys-27-lmcache`, Page 38 |
| Mooncake Transfer Engine (40 GB KV, 128k tokens, Llama3-70B) | `87 GB/s` on `4×200 Gbps` RoCE; `190 GB/s` on `8×400 Gbps` RoCE | `llmsys-28-mooncake`, Page 25 |
| Mooncake Production & Evaluation | `+75%` throughput on Kimi; up to `498%` increase in effective request capacity meeting latency SLOs vs vLLM baselines; `29%–61%` GPU computation cost savings | `llmsys-28-mooncake`, Pages 11, 20, 21 |
| SGLang + Mooncake (3 Prefill + 9 Decode) | `52.3k` input tok/s and `22.3k` output tok/s per node (with DeepEP + EPLB + Double Batch Overlap) | `llmsys-28-mooncake`, Page 29 |

## 5. Failure Modes & Operational Boundaries

1. **Movement Slower Than Recomputation:** If network/storage bandwidth `B_eff` is too low relative to KV bytes per token `b_kv` and GPU prefill rate `R_prefill` (specifically when `b_kv / B_eff >= 1 / R_prefill`), fetching remote KV cache takes longer than recomputing prefill locally.
2. **Low Reuse / Cold Cache Regimes:** When request hit rate falls below the economic break-even threshold (e.g., `~1.06%` in the `llmsys-27-lmcache` Page 9 model) or when unique one-shot prompts dominate, distributed KV pooling adds storage and metadata overhead without recouping GPU FLOPs.
3. **Lossy Optimization Caveats (`llmsys-27-lmcache`, Page 48):** Aggressive KV compression or naive non-prefix concatenation degrades factual and format-sensitive queries unless selective recomputation (CacheBlend) or adaptive quantization (CacheGen) bounds attention error.
4. **Copy Amplification:** In-process KV offloading without zero-copy shared memory wastes PCIe and DRAM bandwidth on redundant host-to-host copies (`llmsys-27-lmcache`, Page 36).

## 6. Verification Lab Link

`labs/lab05_distributed_kv_mooncake_lmcache.py` deterministically models the `waiting_or_movement` crossover between local GPU prefill recomputation, multi-NIC RDMA KV transfer (calibrated to Mooncake's `87 GB/s` and `190 GB/s` RoCE tiers), and compressed transfer (CacheGen), sweeping cache hit rates from `0%` to `90%`.
