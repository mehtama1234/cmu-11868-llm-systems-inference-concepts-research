# MoE Routing and Tensor-Expert Parallelism — Clean Companion Writeup

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research` · **Fundamental Limit:** `boundary_constraint` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** If a giant workshop splits specialists across different rooms so each job only visits a few of them, why can one crowded room still stall the entire workshop?

A router sends each job to only a few specialist rooms instead of every room, which keeps total work small. Every team must still wait at the end of a step until the slowest room finishes and sends results back across the wall between buildings. If too many jobs crowd into one popular room, or if rooms sit across slow walls, the whole workshop stalls.

## 2. 5-Rung Why-Ladder
1. **What changed:** Sparse Mixture-of-Experts replaces each dense feed-forward layer with many smaller expert networks (plus shared experts) sharded across GPUs via Expert Parallelism, while keeping Tensor Parallelism inside a single server node for shared attention layers.
2. **Why it helps:** Each token activates only a small subset of experts (for example, 8 of 256 routed experts in DeepSeek-V3), decoupling total model parameter capacity from per-token floating-point operations.
3. **Why that matters:** Crossing GPU and node boundaries requires synchronous all-to-all dispatch and combine collectives; hardware topology boundaries and per-device load balance directly bound tail latency when one overloaded expert becomes a straggler.
4. **Simple picture:** Eight passport desks sit in two separate terminals; if a dispatcher sends half the travelers to Desk 3 and the bus cannot leave until everyone returns from every desk, Desk 3 dictates the departure time for all passengers.
5. **What would disprove it:** If routing skew (max-to-mean tokens per expert) is removed by balanced load distribution and all-to-all traffic stays within high-bandwidth intra-node NVLink, straggler stall and cross-node communication penalties will collapse to the uniform theoretical floor.

## 3. Analogy & Where It Breaks
- **Familiar example:** A hospital triage desk routes patients to 16 specialist clinics across two buildings, and a family van cannot leave until every patient in the group finishes their clinic visit.
- **Where it breaks:** A clinic can see overflow patients slightly later without erasing their visit, whereas a fixed-capacity MoE expert drops overflow tokens past its capacity cap (passing them only through a residual skip connection), which directly alters model outputs.

## 4. Active-Recall Transfer Check
- **Scenario:** A warehouse uses 8 robotic packing stations synced to a single shipping truck per batch. A new promotion causes 40% of all orders to require the fragile-glass station, and the manager sets a strict cap of 15% of batch orders per station.
- **Question:** *What happens to both batch latency and order completion under the 15% cap compared to removing the cap?*
- **Strong answer:** Predicts that removing the cap causes the fragile-glass station to delay the entire truck by 3.2x the balanced time (straggler barrier), while enforcing the 15% cap bounds truck wait time but drops 25% of total batch orders (over half of fragile orders).
- **Common misconception:** Assumes average station utilization (12.5% per station) determines truck departure time even when one station has 40% of the work.
