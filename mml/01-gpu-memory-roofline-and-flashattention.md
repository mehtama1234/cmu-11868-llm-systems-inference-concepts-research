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
