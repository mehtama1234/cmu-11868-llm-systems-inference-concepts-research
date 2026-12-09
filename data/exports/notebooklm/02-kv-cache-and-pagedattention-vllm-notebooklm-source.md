# cmu-11868-llm-systems-inference-concepts-research — Why do AI servers run out of memory even when most of it sits empty?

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
4. **Custom Fused PagedAttention Kernel:** Rather than gathering non-contiguous blocks into a contiguous buffer, the custom GPU kernel fetches physical blocks on the fly via the block table (composable with FlashAttention). This adds only **5–10% kernel latency** (`llmsys-24`, p. 20), which is vastly outweighed by the 2.5–5× jump in usable batch size (e.g., 8 -> 40 batched requests on 13B/A100-40GB, raising throughput from 0.8 -> 3.2 req/s; `llmsys-24`, p. 12–13, 27).
5. **Copy-on-Write KV Sharing:** Multiple sequences sharing a prompt (parallel sampling, beam search) map their logical prompt blocks to the same physical blocks with reference counts; a block is copied only when two diverging sequences write different tokens into the same last block (`llmsys-24`, p. 28–31). On OPT-13B (A100-40GB, Alpaca trace), vLLM achieves **1.8×** (greedy), **2.4×** (beam width 2), **3.2×** (beam width 4), and **3.5×** (beam width 6) throughput over Orca(Pow2) (`llmsys-24`, p. 40).
6. **Preemption & Recovery:** When physical blocks are exhausted, vLLM preempts whole requests (FCFS) via either CPU swapping or **recomputation** (deleting KV blocks and running a parallel prefill later, which is often faster than small-block PCIe swaps; `llmsys-24`, p. 36–37).

---

## 4. Production Reality: After Memory Fragmentation, CPU Overhead Dominates

In 2025–2026 production vLLM (`llmsys-24`, p. 47–60), eliminating memory fragmentation exposes a second bottleneck: host-side Python overhead. Because a single decode iteration takes only **5–10 ms** (100–200 tok/s)—compared to 100 ms–1+ s in training—even **1 ms of extra CPU overhead cuts throughput by 20%**, and eager Python/PyTorch dispatch can consume up to **50% of overall latency** (`llmsys-24`, p. 49, 55). Modern vLLM addresses this with:
- **Asynchronous Scheduling:** Preparing step $N+1$ on the CPU while the GPU executes step $N$ with zero CPU-GPU synchronization (`llmsys-24`, p. 51–52).
- **GPU-Native Input Preparation (MRV2):** Replacing small CPU PyTorch bookkeeping ops with custom Triton kernels so async scheduling remains compatible with GPU-side speculative rejection sampling (`llmsys-24`, p. 53–54).
- **Piecewise CUDA Graphs:** Splitting the model via `torch.compile` to capture stateless token-wise layers (QKV projections, MLPs) into CUDA Graphs while leaving dynamic, stateful attention in eager mode (`llmsys-24`, p. 56–60).

---

## 5. Evidence Boundaries & Disproof Conditions

- **What PagedAttention Does Not Solve:** Paging removes *wasted capacity* inside HBM, not the *physical HBM capacity ceiling* itself or the *HBM bandwidth* required to read active KV blocks every decode step.
- **Disproof Condition:** If every request in a workload had an identical, known-in-advance fixed output length and zero prompt sharing, contiguous pre-allocation would have 0% fragmentation and PagedAttention's 5–10% kernel indirection overhead would make it slower than a contiguous buffer.

---

# Why do AI servers run out of memory even when most of it sits empty?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, page, binder, slot, share

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does an AI server reject new users for lack of memory when sixty to eighty percent of its reserved memory holds nothing?

Old servers reserve one giant unbroken notebook for every user's maximum possible reply, leaving most slots empty when replies end early. Splitting memory into small fixed pages tracked by a binder lets the server hand out pages only as words appear and share identical opening pages across replies. That removes wasted space and fits far more users at once, unless every reply has the exact same known length with nothing to share.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** PagedAttention partitions each request's KV cache into fixed-size logical KV blocks mapped through a per-request block table to non-contiguous physical HBM blocks allocated on demand, with reference-counted Copy-on-Write sharing across sequences.
2. **Why it helps:** On-demand fixed-block allocation eliminates external fragmentation completely and limits internal fragmentation to at most one partially filled final block per sequence (< block_size tokens), reclaiming the 60-80% of KV memory wasted by contiguous max-length pre-allocation.
3. **Why that matters:** GPU HBM capacity is a hard physical wall (e.g., only ~12 GB remains for KV cache on an A100-40GB serving a 13B model, and sparse MoE models need 32-48x larger batches to saturate experts), so reclaiming wasted KV slots multiplies feasible batch size and throughput per GPU.
4. **Simple picture:** Instead of forcing every hotel guest to reserve an entire unbroken floor in case their family visits, a front desk hands out individual rooms on demand and tracks room numbers on a clipboard.
5. **What would disprove it:** Serve a workload where every request has an identical, known-ahead-of-time output length and zero shared prompts; if paged allocation still increases batch capacity or throughput over contiguous allocation despite its 5-10% block-table kernel indirection cost, the fragmentation explanation is wrong.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A loose-leaf three-ring binder where each essay gets new blank pages only when the current page fills up, and two drafts that start with the same introduction point to the same printed opening pages.
- **Where the analogy breaks:** Flipping to non-contiguous pages in a binder feels slow to a human, whereas on a GPU a custom kernel gathers physical KV blocks via a tiny block table with only 5-10% kernel latency overhead—and when memory fills completely, the server can delete a request's pages and recompute them in parallel instead of swapping them to disk.
- **Boundary / counterexample:** Paging removes wasted space inside HBM but cannot exceed total physical HBM capacity or reduce the memory bandwidth needed to read active KV blocks every decode step; under severe burst traffic, requests must still be preempted, and at 5-10 ms step times host Python dispatch must be hidden with async scheduling and Piecewise CUDA Graphs.
- **Transfer puzzle:** A video-editing cloud cluster reserves a contiguous 20 GB RAM buffer for every user session because a clip might reach 4K resolution, even though most users upload 2 GB clips. As a result, a 128 GB server rejects the 7th user while 110 GB of RAM sits unused. *Predict what changes if the server switches to 64 MB fixed chunks tracked by a per-session index table, and state when that design would actually hurt latency.*
  - *Strong answer:* Predicts concurrency jumps dramatically because unused space is bounded to under 64 MB per session with zero external gaps, and notes it would hurt latency only if every clip had an identical known 20 GB size where chunk lookup adds pure overhead.
  - *Common misconception:* Claims chunking shrinks the size of each video clip itself rather than eliminating empty pre-reserved space.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **KV Cache Internal & External Fragmentation** (empty reserved slots inside a pre-allocated notebook and unusable gaps between notebooks), **PagedAttention & Block Table** (splitting saved token states into fixed pages tracked by a compact binder), **Copy-on-Write KV Block Sharing** (multiple replies sharing the same physical opening pages until their text diverges), **Asynchronous Scheduling & Piecewise CUDA Graphs** (preparing the next step on CPU while GPU runs and recording static layers to remove Python launch stalls)
- **Source:** `research/deep-surveys/02-kv-cache-and-pagedattention-vllm.md` (SHA-256: `12e759472ad1af59…`)
- **What proof does not establish:** Does not prove that PagedAttention reduces per-token HBM bandwidth during decode or that recomputation always beats CPU swapping across all block sizes and interconnect speeds.
