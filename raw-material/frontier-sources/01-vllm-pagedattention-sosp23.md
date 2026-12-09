# Frontier Source: vLLM & PagedAttention (SOSP 2023)

- **Primary URL:** https://arxiv.org/abs/2309.06180 (HTML: https://arxiv.org/html/2309.06180v1)
- **Code Repository:** https://github.com/vllm-project/vllm
- **Authors:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley)
- **Venue / Date:** ACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP 2023), October 23–26, 2023 (arXiv submitted September 12, 2023)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` (Guest Lecture by Woosuk Kwon, 82 slides)
- **Inspection Scope:** `selected_sections_read` (arXiv abstract & §4.2 paging design + complete local guest lecture slides)

## Verified Core Findings & Design
1. **KV-Cache Fragmentation Problem:** Existing serving systems pre-allocate contiguous GPU memory for each request up to its maximum sequence length. Because output length is unknown ahead of time, this causes severe internal fragmentation and external fragmentation; Kwon's CMU 11-868 slides note that only **20–40%** of KV-cache space in prior systems (e.g., Orca) is utilized for actual token states (`llmsys-24`, p. 15–16).
2. **PagedAttention Mechanism:** Inspired by OS virtual memory and paging, PagedAttention partitions each request's KV cache into fixed-size logical KV blocks (commonly 16 tokens per block) mapped via a per-request block table to non-contiguous physical KV blocks in GPU HBM. Physical blocks are allocated on demand as tokens are generated, eliminating external fragmentation and bounding internal fragmentation to at most one partially filled last block per sequence (`< block_size` wasted tokens).
3. **Copy-on-Write KV Sharing:** Because logical blocks point to physical blocks through a block table, multiple sequences (parallel sampling, beam search, shared system prompts) share physical KV blocks with reference counting and copy-on-write only when a block diverges (`llmsys-24`, p. 28–31).
4. **Preemption & Recovery:** Under memory exhaustion, vLLM supports request-level preemption via swapping to CPU RAM or recomputation (with FCFS policy, recomputation is often faster because all token KV states can be recomputed in parallel as a prefill pass; `llmsys-24`, p. 36–37).
5. **Verified Empirical Claims:**
   - **2–4× throughput improvement** at the same latency over FasterTransformer and Orca (arXiv:2309.06180 abstract).
   - On OPT-13B (A100-40GB, ShareGPT trace): **2.4× speedup** for greedy decoding; on Alpaca trace vs. Orca(Pow2): **1.8×** (no beam search), **2.4×** (beam width 2), **3.2×** (beam width 4), **3.5×** (beam width 6) (`llmsys-24`, p. 39–40).
   - Indirection overhead in the custom PagedAttention GPU kernel is **5–10% kernel latency** (`llmsys-24`, p. 20), vastly outweighed by the larger feasible batch size (e.g., 40 vs. 8 batched requests on 13B / A100-40GB, raising throughput from 0.8 to 3.2 reqs/s; `llmsys-24`, p. 12–13).
6. **Production Evolution (2025–2026 vLLM Engine):** Because decode steps run in 5–10 ms (100–200 tok/s), even 1 ms of Python CPU overhead cuts throughput by 20% (`llmsys-24`, p. 49). Modern vLLM adds asynchronous scheduling (one step ahead, zero CPU-GPU sync), GPU-native Triton input preparation, and **Piecewise CUDA Graphs** (capturing stateless token-wise ops while keeping dynamic attention in eager mode; `llmsys-24`, p. 50–60).

## Evidence Boundaries
- PagedAttention reduces KV-cache memory waste and increases maximum batch size, but does not reduce the per-token HBM bandwidth required to stream model weights or KV vectors during memory-bound decode.
- Reported 2–4× throughput gains are measured on OPT-13B / LLaMA benchmarks against contiguous-allocation baselines; actual gains depend on prompt/output length variance and workload sharing patterns.
