# cmu-11868-llm-systems-inference-concepts-research — Why can doing more math make an AI chip finish faster?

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

1. **Tiling with Online Softmax Rescaling:** Softmax couples every key in a row through its maximum $m(x) = \max_i x_i$ and normalizing sum $\ell(x) = \sum_i e^{x_i - m(x)}$. FlashAttention splits $Q, K, V$ into blocks that fit inside fast on-chip SRAM ($M$ bytes). As each $(K_j, V_j)$ block is streamed from HBM into SRAM, the kernel updates running row statistics $(m, \ell)$ and rescales the partial output accumulator $O$ by the ratio of old-to-new denominators before adding the new block's contribution (`2205-14135.txt`, p. 4–5; `llmsys-21`, p. 12).
2. **Backward Recomputation:** Instead of storing the $N \times N$ attention matrix $P$ in HBM, FlashAttention stores only the output $O$ and the $O(N)$ per-row softmax normalization statistics $(m, \ell)$. During the backward pass, it recomputes $S$ and $P$ on-chip in SRAM from blocks of $Q, K, V$.

### Verified IO Complexity & Speedup
- **IO Complexity Theorem (`2205-14135.txt`, p. 2):** FlashAttention reduces HBM accesses from $\Omega(Nd + N^2)$ to $O(N^2 d^2 M^{-1})$, matching the asymptotic lower bound across SRAM sizes $M$.
- **Measured Backward Trade-off (`llmsys-21`, p. 14):** Even though recomputation increases FLOPs by **13%** (66.6 -> 75.2 GFLOPs), HBM reads/writes drop **9×** (40.3 GB -> 4.4 GB) and runtime drops **6×** (41.7 ms -> 7.3 ms).
- **End-to-End Impact (`2205-14135.txt`, p. 1–3; `llmsys-21`, p. 15):** 2–4× speedup with zero approximation (up to 7.6× on GPT-2 attention), 10–20× memory reduction (linear $O(N)$ memory), enabling 16K–64K context lengths.

---

## 4. Frontier Evolution: FlashAttention-3 on Hopper & Blackwell

As hardware evolved from A100 to H100, Tensor Core throughput tripled (624 -> 1,979 TFLOPS FP16) while HBM bandwidth grew only ~1.6× (2.0 -> 3.2–3.35 TB/s), causing FlashAttention-2 utilization to drop from **70% on A100 to 35–40% on H100** (`llmsys-21`, p. 17). Tri Dao's 2026 lecture (`llmsys-21`, p. 18–26) documents four architectural fixes in FlashAttention-3:

1. **Asynchronous Hardware Primitives (`WGMMA` & `TMA`):** Hopper's warp-group matrix multiply (`WGMMA`) reaches peak throughput where `mma.sync` caps at 2/3, and the Tensor Memory Accelerator (`TMA`) copies global-to-shared memory asynchronously while saving registers (`llmsys-03`, p. 17; `llmsys-21`, p. 19).
2. **Overlapping GEMM with Slow Softmax (`MUFU.EX2`):** Special Function Units execute exponentials far slower than Tensor Cores: for head dim 128 and $128 \times 128$ blocks, FP16 `WGMMA` takes 2,048 cycles while `MUFU.EX2` takes 1,024 cycles (50% of WGMMA; on FP8 or Blackwell both take 1,024 cycles; `llmsys-21`, p. 20). Inter-warpgroup pingpong scheduling raises H100 throughput from **580 -> 640 TFLOPS**, and 2-stage intra-warpgroup overlapping raises it to **670 TFLOPS** (`llmsys-21`, p. 21–22).
3. **Persistent Kernels:** Launching a fixed grid of CTAs equal to the SM count and overlapping TMA epilogue stores with next-tile prologues lifts throughput from **670 -> 700 TFLOPS** (`llmsys-21`, p. 25–26).
4. **FP8 with Hadamard Incoherent Processing:** Multiplying $Q$ and $K$ by a random orthogonal matrix $J$ ($JJ^\top = I$, preserving $QK^\top = (QJ)(KJ)^\top$) spreads activation outliers across dimensions, reducing FP8 quantization error by **2.6×** (`llmsys-21`, p. 24).

---

## 5. Evidence Boundaries & Disproof Conditions

- **Where FlashAttention Helps Most:** Long-context prefill and training where $N \gg d$ and standard attention would otherwise spill $O(N^2)$ intermediates to HBM.
- **Where It Does Not Escape Memory Bandwidth:** During single-token autoregressive decode ($N_q = 1$), arithmetic intensity per KV head is bounded by ~1 FLOP/byte (or GQA group size) regardless of tiling, because every cached key/value vector in HBM is read once per decode step.
- **Disproof Condition:** If a workload's sequence length $N$ is tiny (so $S$ and $P$ already fit in L2/SRAM) or if a hardware accelerator has infinite HBM bandwidth relative to compute ($I_{\text{ridge}} \ll 1$), tiling and backward recomputation would add extra FLOPs without reducing wall-clock time.

---

# Why can doing more math make an AI chip finish faster?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** workbench, warehouse, trip, chunk, score

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a computer chip finish a long reading task much faster when it repeats some math instead of saving every intermediate score?

An AI chip computes far faster than it can carry numbers from its large slow warehouse to its tiny fast workbench. Working on one small chunk at a time keeps every temporary score on the workbench and cuts warehouse trips by up to nine times. Repeating a little math on the workbench beats waiting on slow warehouse trips, unless the input is so short that every score already fits on the workbench.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** FlashAttention splits query, key, and value matrices into SRAM-sized tiles, rescales running softmax statistics online inside on-chip SRAM without writing the N-by-N score matrix to HBM, and recomputes attention scores in SRAM during the backward pass instead of storing them in HBM.
2. **Why it helps:** Eliminating reads and writes of the N-by-N attention matrix between slow HBM (~500 cycles, 1.5-3.35 TB/s) and fast on-chip SRAM (~5 cycles, ~19 TB/s) reduces HBM byte movement from Omega(Nd + N^2) to O(N^2 d^2 M^-1) and keeps arithmetic units fed.
3. **Why that matters:** Modern GPUs stall on off-chip data movement rather than arithmetic throughput (naive FP32 matmul on A100 uses only 2.48% of peak FP32 FLOPs; FlashAttention backward does 13% more FLOPs yet cuts HBM IO 9x and runtime 6x), so cutting HBM trips removes the primary waiting bottleneck on long sequences.
4. **Simple picture:** A carpenter who walks across a giant warehouse for every single screw spends all day walking; carrying a small tray of screws to the workbench and re-measuring one mark on the spot finishes the table six times sooner.
5. **What would disprove it:** Run attention on a very short sequence where the entire N-by-N score matrix already fits inside on-chip SRAM/L2, or on a hypothetical chip whose HBM bandwidth exceeds compute demand (ridge point below 1 FLOP/byte); if recomputation and tiling still beat standard unfused attention in wall-clock time there, the HBM-movement explanation is wrong.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Cooking a stew by bringing a small cutting board of chopped ingredients next to the stove instead of walking back to a basement pantry after every single carrot slice.
- **Where the analogy breaks:** In cooking, you do not have to rescale a running weighted average when a new batch of ingredients arrives; in tiled attention, softmax couples every key in a row, so each new tile must rescale earlier partial outputs by the updated maximum and sum.
- **Boundary / counterexample:** During single-token autoregressive decode (query length 1), every cached key and value vector must still be read from HBM once per step, so tiling cannot turn decode attention into a compute-bound kernel; likewise, for tiny sequences that already fit in cache, recomputation adds FLOPs with no IO savings.
- **Transfer puzzle:** A data engineer processes a 100 GB customer table stored on a slow network disk by running three separate Python scripts that each read the full table, transform one column, and write a new 100 GB file back to disk. A colleague suggests fusing all three steps into one streaming pass that recomputes a small lookup hash in CPU cache instead of saving it to disk. *Predict which pipeline finishes sooner and name the condition under which the single-pass design stops helping.*
  - *Strong answer:* Predicts the fused streaming pass finishes much sooner because network disk movement is far slower than CPU cache math, and notes it stops helping when the table is tiny enough to sit in RAM or when the recomputed hash is heavier than the disk transfer.
  - *Common misconception:* Assumes recomputing the lookup hash makes the single-pass pipeline slower because it performs more total CPU instructions.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity & Roofline Model** (ratio of math work done on the workbench per byte carried from the warehouse), **HBM vs. On-Chip SRAM** (the large slow warehouse (~500 cycles) versus the tiny fast workbench (~5 cycles)), **IO-Aware Tiling & Online Softmax Rescaling** (working chunk by chunk on the workbench while adjusting the running score totals), **FlashAttention-3 (WGMMA, TMA, Pingpong & Persistent Kernels)** (overlapping warehouse deliveries, matrix math, and slow exponential steps on Hopper GPUs)
- **Source:** `research/deep-surveys/01-gpu-memory-roofline-and-flashattention.md` (SHA-256: `00309dc9532dd3a9…`)
- **What proof does not establish:** Does not prove that tiling eliminates HBM bandwidth bottlenecks during single-token decode or that FP8 Hadamard incoherent processing preserves accuracy across all reasoning tasks without calibration.
