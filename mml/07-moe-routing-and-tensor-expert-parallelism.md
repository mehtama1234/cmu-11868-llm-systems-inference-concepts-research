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
