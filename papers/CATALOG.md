# Evidence Findings Catalog (`cmu-11868-llm-systems-inference-concepts-research`)

- **Review Gate:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Ledger:** [`papers/findings-ledger.json`](findings-ledger.json) — 16 SHA-256-verified entries (10 flagship CMU 11-868 primary course anchors + 6 frontier LLM serving systems sources)
- **Purpose:** Summarize all 16 pinned LLM systems & inference findings across **4 Lenses** (`course`, `academia`, `industrial_lab`, `industry`) and the **6 Fundamental Limits**, highlighting concrete serving trade-offs and verified failure boundaries.

---

## 1. Distribution Across Lenses & Fundamental Limits

### By Lens (`16` entries)
| Lens | Count | Pinned Entries |
| :--- | :---: | :--- |
| **`course`** (CMU 11-868 Lectures & OSDI Paper) | 10 | `cmu11868-llmsys21-flashattention-tridao`, `cmu11868-llmsys24-vllm-woosuk-kwon`, `cmu11868-llmsys22-radixattention-scheduler`, `cmu11868-llmsys29-disaggregation-hao-zhang`, `cmu11868-llmsys28-mooncake-ktransformers`, `cmu11868-llmsys27-lmcache-junchen-jiang`, `cmu11868-llmsys26-dynamo-vikram-mailthody`, `cmu11868-llmsys17-moe-expert-parallelism`, `cmu11868-llmsys19-quantization-basics`, `cmu11868-osdi22-orca-iteration-scheduling` |
| **`academia`** (Flagship Serving Systems Papers) | 3 | `sosp23-vllm-pagedattention`, `neurips24-sglang-radixattention`, `osdi24-distserve-disaggregation` |
| **`industry`** (Production Datacenter Serving) | 2 | `fast25-mooncake-kvcache-centric`, `nvidia-dynamo-distributed-inference` |
| **`industrial_lab`** (Frontier Inference R&D) | 1 | `arxiv2503-eagle3-speculators` |

### By Fundamental Limit (`16` entries)
| Fundamental Limit | Count | Core LLM Systems Constraint | Pinned Entries |
| :--- | :---: | :--- | :--- |
| **`waiting_or_movement`** | 7 | HBM memory-bandwidth wall (`O(N^2)` attention I/O), static-batch head-of-line stalls, redundant prefix recomputation, RDMA/DRAM/SSD KV fetch crossover | `cmu11868-llmsys21-flashattention-tridao`, `cmu11868-llmsys22-radixattention-scheduler`, `cmu11868-llmsys28-mooncake-ktransformers`, `cmu11868-llmsys27-lmcache-junchen-jiang`, `cmu11868-osdi22-orca-iteration-scheduling`, `neurips24-sglang-radixattention`, `fast25-mooncake-kvcache-centric` |
| **`boundary_constraint`** | 3 | Contiguous HBM KV-cache fragmentation (`20–40%` utilization), MoE hot-expert stragglers vs. capacity-factor token dropping | `cmu11868-llmsys24-vllm-woosuk-kwon`, `cmu11868-llmsys17-moe-expert-parallelism`, `sosp23-vllm-pagedattention` |
| **`feedback_or_delay`** | 3 | Serial autoregressive token dependency, prefill-decode interference spiking TPOT, speculative rollout drift & verification overhead | `cmu11868-llmsys29-disaggregation-hao-zhang`, `osdi24-distserve-disaggregation`, `arxiv2503-eagle3-speculators` |
| **`incentive_or_proxy_gap`** | 2 | Raw token throughput proxy hiding TTFT/TPOT SLO violations and inflating `$/M` good tokens at AI-factory scale | `cmu11868-llmsys26-dynamo-vikram-mailthody`, `nvidia-dynamo-distributed-inference` |
| **`information`** | 1 | Bit-width quantization precision loss, activation outlier clipping, and layer-wise error accumulation | `cmu11868-llmsys19-quantization-basics` |
| **`sample_support`** | 0 | *(Appears secondarily in draft-model training data scaling for EAGLE-3 and Zipfian MoE expert load estimation.)* | — |

---

## 2. Core LLM Systems Engineering Trade-Off Matrices

### Matrix A: GPU Kernels, Quantization & Memory Virtualization
| Mechanism | Classical Baseline | Frontier Evolution | Measured / Verified Delta | Where It Breaks | Pinned Sources |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exact Attention & Roofline** | Materializing `N x N` `S = QK^T` and `Softmax(S)` in HBM | **FlashAttention + Persistent Kernels + Hadamard FP8** | Eliminates `O(N^2)` HBM traffic; persistent CTAs lift `670 -> 700 TFLOPS`; Hadamard cuts outlier FP8 error `2.6x` | Causal tile imbalance idles SMs without work scheduling; small-batch decode stays bandwidth-bound | `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt` |
| **KV-Cache Memory Allocation** | Contiguous pre-allocation up to max sequence length (`20–40%` KV utilization) | **PagedAttention (`vLLM`) + Async Scheduling + Piecewise CUDA Graphs** | `2–4x` throughput (`8 -> 40` batch on 13B/A100, `0.8 -> 3.2 reqs/s`); CoW beam-6 `3.5x`; only `5–10%` kernel indirection | `1 ms` Python CPU overhead at `5 ms` decode cuts throughput `20%`; does not reduce per-token weight/KV bandwidth | `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt`; `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md` |
| **Low-Precision Inference** | FP16/FP32 weights (`140 GB` Llama-70B; `>400 GB` DeepSeek-V3) | **BF16/INT8 + Packed `HFMA2` + Layer-Wise PTQ** | `2x` packed arithmetic rate via `HFMA2`; shrinks memory footprint to unlock larger decode batches | Layer-wise quantization accumulates error; activation outliers break uniform INT8 without mixed precision | `raw-material/auto-ingested/llmsys-19-quantization-da7a2abad092c802b03672ce1cc7bee9.txt` |

### Matrix B: Scheduling, Prefix Reuse, Disaggregation & Distributed KV Pools
| Mechanism | Classical Baseline | Frontier Evolution | Measured / Verified Delta | Where It Breaks | Pinned Sources |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Batching & Prefix Caching** | Request-level static batching (FasterTransformer) | **Orca Iteration-Level + SGLang RadixAttention + Cache-Aware Routing** | Orca `36.9x` vs. FasterTransformer on GPT-3 175B; RadixAttention `6.4x` structured programs; cache-aware routing lifts hits `20% -> 75%` (`82.7K -> 158.6K tok/s`) | Zero gain on unique single-shot prompts; longest-prefix reordering can starve unique prompts without aging | `raw-material/auto-ingested/osdi22-yu.txt`; `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt`; `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md` |
| **Prefill-Decode Isolation** | Co-located continuous batching with coupled parallelism | **DistServe Disaggregation (`xPyD` Pools + NVLink/IB Migration)** | `7.4x` more requests or `12.6x` tighter SLOs (`>90%` attainment); `2.0x–4.48x` per-GPU goodput vs. vanilla vLLM | Weight duplication hurts 1–2 GPU clusters; static `xPyD` ratios misbalance when prompt/output mix shifts | `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt`; `raw-material/frontier-sources/03-distserve-osdi24.md` |
| **Cluster-Wide KV Pooling** | Engine-local GPU HBM KV cache discarded on eviction | **Mooncake (DRAM/SSD/RDMA + Early Rejection) & LMCache (`LMCacheMP`)** | Mooncake `525%` long-context throughput gain & `+75%` production Kimi load; LMCache cuts `O(M^2) -> O(Ms)` outside engine loop | Slow non-RDMA networks drop below the transfer-vs-recomputation crossover bandwidth | `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt`; `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt`; `raw-material/frontier-sources/04-mooncake-fast25.md` |

### Matrix C: Speculative Decoding, Sparse MoE & AI-Factory Economics
| Mechanism | Classical Baseline | Frontier Evolution | Measured / Verified Delta | Where It Breaks | Pinned Sources |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Autoregressive Decode Latency** | 1 token per full target-model weight stream; feature-level EAGLE-1/2 | **EAGLE-3 (Direct Token Prediction + Multi-Layer Fusion + Training-Time Test)** | Up to `6.5x` batch-1 speedup (`~1.4x` over EAGLE-2); `1.38x` throughput at batch `64` in SGLang | At large batches near the compute roofline, draft verification steals Tensor Core FLOPs; high entropy lowers acceptance | `raw-material/frontier-sources/06-eagle3-speculators.md` |
| **Sparse MoE Parallelism** | Dense FFN scaling & naive All-to-All dispatch | **EP + TP/DP Coordination & KTransformers Intensity-Aware CPU Offload** | Decouples capacity from per-token FLOPs; offloads `~654B` low-intensity routed experts to DRAM/AMX while keeping `~5B` MLA on GPU | Zipfian routing skew creates hot-expert stragglers; tight capacity factors drop overflow tokens | `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt`; `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt` |
| **Datacenter Goodput Economics** | Optimizing raw tokens/s on aggregated workers | **NVIDIA Dynamo (Disaggregation + Smart Router + Planner + NIXL)** | Aligns `100K–200K` GPU AI factories to independent TTFT/TPOT SLOs and `$/M` good tokens across vLLM/SGLang/TRT-LLM | Single-node setups pay coordination overhead without gain; vendor multipliers require workload reproduction | `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt`; `raw-material/frontier-sources/05-nvidia-dynamo.md` |

---

## 3. Complete 16-Entry Pinned Ledger Index

| # | `paper_id` | Lens | Fundamental Limit | Pinned Local Source | SHA-256 (prefix) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `cmu11868-llmsys21-flashattention-tridao` | `course` | `waiting_or_movement` | `raw-material/auto-ingested/llmsys-21-flashattention-tridao2026-4-50476379a6127697ae7fbf974a.txt` | `f5d8bc4c07b3` |
| 2 | `cmu11868-llmsys24-vllm-woosuk-kwon` | `course` | `boundary_constraint` | `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` | `5af5dfe3e20e` |
| 3 | `cmu11868-llmsys22-radixattention-scheduler` | `course` | `waiting_or_movement` | `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` | `73d5b43aa19b` |
| 4 | `cmu11868-llmsys29-disaggregation-hao-zhang` | `course` | `feedback_or_delay` | `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt` | `056c55158524` |
| 5 | `cmu11868-llmsys28-mooncake-ktransformers` | `course` | `waiting_or_movement` | `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt` | `88d6c0c07ba2` |
| 6 | `cmu11868-llmsys27-lmcache-junchen-jiang` | `course` | `waiting_or_movement` | `raw-material/auto-ingested/llmsys-27-lmcache-junchenjiang-c21828fe582270cb5e08b4a21a002956.txt` | `f4d046f4ffa9` |
| 7 | `cmu11868-llmsys26-dynamo-vikram-mailthody` | `course` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` | `1252b2cc96da` |
| 8 | `cmu11868-llmsys17-moe-expert-parallelism` | `course` | `boundary_constraint` | `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt` | `36006d410323` |
| 9 | `cmu11868-llmsys19-quantization-basics` | `course` | `information` | `raw-material/auto-ingested/llmsys-19-quantization-da7a2abad092c802b03672ce1cc7bee9.txt` | `bb0d6876c364` |
| 10 | `cmu11868-osdi22-orca-iteration-scheduling` | `course` | `waiting_or_movement` | `raw-material/auto-ingested/osdi22-yu.txt` | `b17d631202a9` |
| 11 | `sosp23-vllm-pagedattention` | `academia` | `boundary_constraint` | `raw-material/frontier-sources/01-vllm-pagedattention-sosp23.md` | `cb15ccf83c8b` |
| 12 | `neurips24-sglang-radixattention` | `academia` | `waiting_or_movement` | `raw-material/frontier-sources/02-sglang-radixattention-neurips24.md` | `1c0f6ce373b8` |
| 13 | `osdi24-distserve-disaggregation` | `academia` | `feedback_or_delay` | `raw-material/frontier-sources/03-distserve-osdi24.md` | `a4a94dc67236` |
| 14 | `fast25-mooncake-kvcache-centric` | `industry` | `waiting_or_movement` | `raw-material/frontier-sources/04-mooncake-fast25.md` | `43db55177c0a` |
| 15 | `nvidia-dynamo-distributed-inference` | `industry` | `incentive_or_proxy_gap` | `raw-material/frontier-sources/05-nvidia-dynamo.md` | `54675e48a532` |
| 16 | `arxiv2503-eagle3-speculators` | `industrial_lab` | `feedback_or_delay` | `raw-material/frontier-sources/06-eagle3-speculators.md` | `25acd427d4d8` |
