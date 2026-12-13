# cmu-11868-llm-systems-inference-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-13`) | Files: 1

## Source: `analysis/survey/themes-and-3-lens-survey.md`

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
- **Industry Production Signal:** In serving, decode attention ($N_q = 1$) remains severely memory-bandwidth-bound even with fused kernels, while Special Function Units (`MUFU.EX2` for softmax) consume 50% of WGMMA cycles on H100 and tie WGMMA cycles on FP8/Blackwell (`llmsys-21`, p. 20). Furthermore, custom kernels break portability across hardware generations and require hand-tuned persistent scheduli
