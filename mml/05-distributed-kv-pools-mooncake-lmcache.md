# Distributed KV Cache Pools: Mooncake and LMCache

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notes, shelf, trip, wait, reuse

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** When many people ask questions about the same long book, should a team re-read the whole book each time or fetch saved notes from a shared shelf?

Reading a long book again from page one takes far more work than pulling saved notes from a shared shelf. Keeping those notes across cheaper rooms lets every worker reuse them instead of starting over. This choice only saves time when the trip to fetch the notes is shorter than the wait to re-read the book.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Mooncake and LMCache move saved prompt notes (KV cache tensors) out of isolated per-GPU memory into a shared multi-tier pool across CPU RAM, SSD, and remote nodes linked by zero-copy RDMA and optional selective blending or compression.
2. **Why it helps:** When a new request shares a prompt prefix or retrieved document chunk, the worker pulls the saved intermediate states over high-bandwidth links instead of repeating quadratic prefill matrix multiplications from scratch.
3. **Why that matters:** A single GPU generates terabytes of KV state per day and cannot keep active contexts in local VRAM alone; pooling across cheaper memory tiers removes redundant prefill compute as long as network movement stays faster than recomputation.
4. **Simple picture:** A kitchen keeps pre-chopped ingredients in a shared cold room connected by a fast conveyor belt, so cooks grab what they need in seconds instead of chopping the same crate of vegetables from scratch for every order.
5. **What would disprove it:** If effective transfer bandwidth drops below the KV bytes-per-token divided by local prefill time per token—or if prompt reuse falls below the storage break-even hit rate (~1.06% in the LMCache cost model)—fetching remote KV cache will be slower or costlier than local recomputation.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A law firm stores annotated case summaries in a central filing room connected by a pneumatic tube so any lawyer can pull the summary instead of re-reading a 500-page brief from page one.
- **Where the analogy breaks:** Paper summaries stay valid when you staple two cases together in any order, whereas concatenating two independently cached document chunks omits cross-attention between them unless selective recomputation (such as CacheBlend) repairs the interaction.
- **Boundary / counterexample:** If link bandwidth is too low relative to KV size per token, or if requests rarely repeat prefixes (hit rate below break-even), moving KV tensors across tiers adds latency and storage cost without beating local recomputation.
- **Transfer puzzle:** A video-editing studio stores pre-rendered background scenes on a remote NAS linked over a slow 1 Gbps office cable, while each workstation has a fast local GPU that can render a 10 GB scene in 2 seconds. *Will fetching the pre-rendered scene from the remote NAS speed up the editors, and what change would flip the outcome?*
  - *Strong answer:* Predicts fetching will be much slower (10 GB over 1 Gbps takes ~80s vs 2s local render) because movement time exceeds recompute time; upgrading to high-bandwidth RDMA/local NVMe or compressing the transfer below 2s flips the answer.
  - *Common misconception:* Assumes reusing cached work is always faster than recomputing, ignoring the transfer bandwidth bottleneck.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Distributed KV Cache Pool (Mooncake Store / LMCacheMP)** (shared shelf across CPU RAM, SSD, and remote nodes holding saved prompt notes), **Zero-Copy Multi-NIC RDMA Transfer** (fast direct trip moving saved notes between nodes without extra memory copies), **CacheBlend (Selective KV Recomputation)** (updating a small slice of saved notes so two separately cached documents still cross-reference each other), **CacheGen (In-Line KV Compression)** (packing saved notes into a smaller binary stream so the trip over the network takes less time)
- **Source:** `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt` (SHA-256: `88d6c0c07ba2a000…`)
- **What proof does not establish:** Reported speedups (e.g., Mooncake 87–190 GB/s RoCE transfers, +75% Kimi throughput, LMCache 2.4x–10.8x TTFT reduction) depend on high-bandwidth RDMA/PCIe topologies and sufficient prefix or RAG reuse; they do not guarantee gains on one-shot uncached prompts or slow WAN links.
