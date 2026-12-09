# cmu-11868-llm-systems-inference-concepts-research — MoE Routing and Tensor-Expert Parallelism

# Deep Survey 07: MoE Routing and Tensor-Expert Parallelism

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `07-moe-routing-and-tensor-expert-parallelism`  
> **Fundamental Limit:** `boundary_constraint`  
> **Verification Lab:** `labs/lab07_moe_routing_expert_parallelism.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (MoE Architecture, Expert Parallelism, DeepSeek-V3 MoE) | `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt` | `36006d410323c0d3a5c7575a005cb1d966e161bf2488b4c440c0a39da590e051eb` | `complete_source_read` (Pages 1–38 of 38) |
| Primary (Tensor Parallelism & Pipeline Parallelism Boundaries) | `raw-material/auto-ingested/llmsys-16-model-parallel-83b41612547620ee0e172caa1ee448ed.txt` | `c56144f6a08d8c22b93aa0adf506c2ea42860b7cfd1543569d8e9e1576547f3a` | `complete_source_read` (Pages 1–36 of 36) |

## 2. Executive Thesis

Dense LLM scaling runs into two coupled physical limits: single-GPU memory capacity cannot hold hundreds of billions of parameters (`llmsys-16-model-parallel`, Page 3), and activating every weight for every token makes compute grow linearly with total parameter count (`llmsys-17-moe`, Pages 3–4). **Sparse Mixture-of-Experts (MoE)** decouples model capacity from per-token FLOPs by replacing each dense Feed-Forward Network (FFN) with `M` smaller expert FFNs and a learned router that activates only the top-`k` experts per token (`llmsys-17-moe`, Pages 5–8).

However, executing MoE across a GPU cluster shifts the primary bottleneck to a **`boundary_constraint`**: splitting experts across devices (**Expert Parallelism**, GShard) and splitting shared attention/dense projections inside a node (**Tensor Parallelism**) forces synchronous **all-to-all dispatch/combine** collectives across device boundaries. Because every rank must wait at the synchronization barrier until the single most overloaded expert finishes, **routing imbalance creates straggler latency**, while crossing node boundaries inflates all-to-all communication latency linearly with device count (`llmsys-17-moe`, Pages 15–16, 19, 24, 30).

## 3. First-Principles Mechanism & Architecture

### 3.1 Model Parallelism Topology Boundaries (`llmsys-16-model-parallel`)
- **Tensor Parallelism (TP, Pages 26–31, 33):** Splits matrix multiplications across GPUs—column-parallel first FFN projection `A = [A_1, A_2]` paired with row-parallel second projection `B = [B_1; B_2]` avoids an intermediate all-reduce (`Z = Y_1 B_1 + Y_2 B_2`), and Self-Attention splits cleanly across heads. Because TP still requires frequent collective synchronization (`all-reduce` / `all-gather`), **Takeaway #1 (Page 33)** establishes a strict topology boundary: use TP **within a single `g`-GPU server node** (over fast NVLink/NVSwitch), and use Pipeline Parallelism (PP) or other sharding across servers.
- **Pipeline Parallelism (PP, Pages 5–17):** Splits layers across devices; naive PP leaves `K-1` of `K` devices idle. GPipe micro-batching reduces bubble overhead to `O((K-1) / (M + K - 1))` (negligible when `M > 4K`, Page 11), and PipeDream-Flush 1F1B cuts peak in-flight activation memory in half (e.g., at most 4 vs. 8 micro-batches, Page 16).

### 3.2 Sparse MoE Architecture & DeepSeek-V3 Specialization (`llmsys-17-moe`)
- **Switch Transformer & Top-k Routing (Pages 5–7):** Replaces the FFN with multiple expert FFNs and a gating network `G` that routes each token to top-1 (Switch) or top-`k` experts. In Mixtral 8×7B, total parameters are `47B` rather than `56B` because attention and embeddings are shared across experts (`Page 10`).
- **Shared + Fine-Grained Routed Experts (Pages 8, 28–29):** Introduced in DeepSpeed-MoE and refined in DeepSeek-MoE / DeepSeek-V3 (`670B` total parameters): every token always passes through **shared expert(s)** capturing common knowledge plus top-`k` **fine-grained routed experts** capturing token-specific specialization.
- **DeepSeek-V3 MoE Verified Configuration (`llmsys-17-moe`, Page 29):**
  - `vocab = 129,280`, `dimension = 7,168`, `num_layer = 61` (`3` lowest dense layers, remainder MoE), `num_head = 128`
  - `dim_ffn = 18,432`, `moe_dim = 2,048`
  - `num_shared_experts = 1`, `num_routed_experts = 256`, `num_activated_experts = 8`
  - `num_expert_group = 8`, `num_limited_group = 4` (constraining each token's routed experts to at most 4 of 8 groups to bound cross-node communication fan-out).

### 3.3 Hybrid Tensor + Expert Parallelism & All-to-All Bottlenecks (`llmsys-17-moe`, Pages 15–24, 30–31)
- **Expert Parallelism (GShard, Pages 15–16):** Places distinct experts on distinct GPUs while replicating (or tensor-slicing) non-expert layers (embeddings, attention, router). Execution requires two **all-to-all** collectives per MoE layer: `all-to-all dispatch` (send tokens to the GPU holding their selected expert) and `all-to-all combine` (return expert outputs to the original device).
- **Coordinated TP + EP + DP (DeepSpeed-MoE, Pages 21–24):** Partition non-expert parameters (Attention) with Tensor Parallelism inside a node, group tokens sharing the same expert critical path via Expert Parallelism, fuse gating into a single kernel with a dense token-to-expert mapping table (`>6×` reduction in MoE kernel latency, Page 23), and replace flat all-to-all (whose latency grows linearly with devices) with **hierarchical all-to-all** (`Page 24`).
- **Load Balancing & Straggler Control (Pages 19, 30–31):** Without regularization, routers suffer **routing collapse** onto a few popular experts. DeepSeek-MoE adds both an **Expert-Level Balance Loss** (`L_ExpBal = α_1 Σ f_i P_i`) and a **Device-Level Balance Loss** (`L_DevBal = α_2 Σ f_j P_j` over device groups, Page 30), paired in production with **DeepEP** (MoE-specialized EP communication library) and **EPLB** (Expert Parallelism Load Balancer, Page 31).

## 4. Verified Quantitative Evidence (From Local Sources)

| System / Model | Verified Metric / Spec | Exact Slide Citation |
| --- | --- | --- |
| GPipe pipeline bubble | `O((K-1)/(M+K-1))`; negligible when micro-batches `M > 4K` | `llmsys-16-model-parallel`, Page 11 |
| PipeDream-Flush 1F1B | In-flight micro-batches reduced to at most `4` vs `8` in GPipe (assuming `1B = 2F`) | `llmsys-16-model-parallel`, Page 16 |
| Mixtral 8×7B parameter sharing | `47B` total parameters (not `56B`) because attention and embeddings are shared | `llmsys-17-moe`, Page 10 |
| DeepSpeed-MoE kernel fusion | Fused gating kernel + dense token-to-expert map yields `>6×` reduction in MoE kernel latency | `llmsys-17-moe`, Page 23 |
| DeepSeek-V3 MoE architecture | `670B` params, `61` layers (`3` dense), `1` shared + `256` routed experts (`8` activated), `8` expert groups (`4` limited groups) | `llmsys-17-moe`, Page 29 |
| All-to-all scaling | Flat all-to-all latency increases linearly with number of EP devices | `llmsys-17-moe`, Page 24 |

## 5. Failure Modes & Operational Boundaries

1. **Routing Skew / Straggler Amplification:** Because `all-to-all combine` is a synchronous barrier, a single "hot" expert receiving `3×` the mean token share forces all other EP ranks to sit idle waiting for that straggler GPU.
2. **Capacity Factor vs. Token Dropping:** Enforcing a hard per-expert capacity cap (`capacity_factor × mean_tokens`) bounds worst-case straggler latency, but any overflow tokens are dropped (bypassing the expert via residual connection), trading latency stability for model quality degradation.
3. **Cross-Node Communication Cliff:** Extending TP beyond a single `g`-GPU node (`llmsys-16-model-parallel`, Page 33) or scaling flat EP all-to-all across too many nodes (`llmsys-17-moe`, Page 24) causes interconnect latency to dominate sparse FFN compute.
4. **Small-Data Overfitting & Memory Footprint:** MoE models can overfit on small datasets (`llmsys-17-moe`, Page 11), and keeping all `256` experts resident in GPU HBM demands large aggregate VRAM even though only `8` experts activate per token (`Page 20`).

## 6. Verification Lab Link

`labs/lab07_moe_routing_expert_parallelism.py` deterministically simulates token routing across EP ranks under uniform vs. skewed (Zipf-like) expert popularity, measuring straggler compute latency, token drop rate under finite capacity factors, and linear vs. hierarchical all-to-all communication overhead.

---

# MoE Routing and Tensor-Expert Parallelism

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** router, rooms, crowd, wait, wall

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** If a giant workshop splits specialists across different rooms so each job only visits a few of them, why can one crowded room still stall the entire workshop?

A router sends each job to only a few specialist rooms instead of every room, which keeps total work small. Every team must still wait at the end of a step until the slowest room finishes and sends results back across the wall between buildings. If too many jobs crowd into one popular room, or if rooms sit across slow walls, the whole workshop stalls.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Sparse Mixture-of-Experts replaces each dense feed-forward layer with many smaller expert networks (plus shared experts) sharded across GPUs via Expert Parallelism, while keeping Tensor Parallelism inside a single server node for shared attention layers.
2. **Why it helps:** Each token activates only a small subset of experts (for example, 8 of 256 routed experts in DeepSeek-V3), decoupling total model parameter capacity from per-token floating-point operations.
3. **Why that matters:** Crossing GPU and node boundaries requires synchronous all-to-all dispatch and combine collectives; hardware topology boundaries and per-device load balance directly bound tail latency when one overloaded expert becomes a straggler.
4. **Simple picture:** Eight passport desks sit in two separate terminals; if a dispatcher sends half the travelers to Desk 3 and the bus cannot leave until everyone returns from every desk, Desk 3 dictates the departure time for all passengers.
5. **What would disprove it:** If routing skew (max-to-mean tokens per expert) is removed by balanced load distribution and all-to-all traffic stays within high-bandwidth intra-node NVLink, straggler stall and cross-node communication penalties will collapse to the uniform theoretical floor.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital triage desk routes patients to 16 specialist clinics across two buildings, and a family van cannot leave until every patient in the group finishes their clinic visit.
- **Where the analogy breaks:** A clinic can see overflow patients slightly later without erasing their visit, whereas a fixed-capacity MoE expert drops overflow tokens past its capacity cap (passing them only through a residual skip connection), which directly alters model outputs.
- **Boundary / counterexample:** When routing collapses onto a few hot experts, when capacity factors are set too tight (causing token drops), or when Tensor Parallelism or flat all-to-all crosses slow inter-node boundaries, communication and straggler waits erase sparse-compute savings.
- **Transfer puzzle:** A warehouse uses 8 robotic packing stations synced to a single shipping truck per batch. A new promotion causes 40% of all orders to require the fragile-glass station, and the manager sets a strict cap of 15% of batch orders per station. *What happens to both batch latency and order completion under the 15% cap compared to removing the cap?*
  - *Strong answer:* Predicts that removing the cap causes the fragile-glass station to delay the entire truck by 3.2x the balanced time (straggler barrier), while enforcing the 15% cap bounds truck wait time but drops 25% of total batch orders (over half of fragile orders).
  - *Common misconception:* Assumes average station utilization (12.5% per station) determines truck departure time even when one station has 40% of the work.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Expert Parallelism (GShard / DeepEP / EPLB)** (placing different specialist rooms on separate GPUs and balancing their crowds), **Tensor Parallelism (Intra-Node)** (splitting shared matrix math only across GPUs inside the same fast-linked server), **All-to-All Dispatch and Combine** (two synchronized trips sending jobs across device walls to specialist rooms and bringing results back), **Expert-Level & Device-Level Balance Loss** (penalties that keep the router from crowding all jobs into a few rooms)
- **Source:** `raw-material/auto-ingested/llmsys-17-moe-3aa3125f9ccdd4bb7109ef077fbe9260.txt` (SHA-256: `36006d410323c0d3…`)
- **What proof does not establish:** Lecture slides document DeepSeek-V3's 256-routed/8-active/4-limited-group layout, DeepSpeed-MoE's >6x kernel fusion gain, and linear all-to-all growth, but do not specify exact latency numbers for every cluster interconnect fabric or workload skew distribution.
