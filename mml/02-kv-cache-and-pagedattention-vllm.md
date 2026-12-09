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
