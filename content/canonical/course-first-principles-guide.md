---
course: cmu-11868-llm-systems-inference-concepts-research
fundamental_limit: waiting_or_movement
review_status: draft_awaiting_meaning_review
claims_allowed: false
---

# Language Model Inference Systems From First Principles

> Serving live language models cheaply and smoothly comes down to managing conversation memory without fragmentation, grouping active users continuously, and separating prompt reading from word writing.

## Conversation Memory Layout Decides How Many Users One Server Can Hold
<!-- section:core -->
*Allocating fixed oversized memory slots for every chat wastes most of a chip's memory, starving batch size and driving up serving cost.*

**The Question:** Why do naive language-model servers run out of memory with only a handful of live users, and how do paged memory and continuous grouping multiply throughput?

Every live user conversation grows one word at a time to an unpredictable length. If a server reserves one huge contiguous block for every user's worst-case conversation length, over half of chip memory sits empty while new users wait in line. Slicing conversation memory into small reusable pages — just like virtual memory — frees that wasted space immediately. Pairing paged memory with continuous per-word grouping and draft-and-verify word guessing keeps chips busy and replies fast.

## Five Whys: From Memory-Starved Servers Down to Paged Serving Physics
<!-- section:whys -->
*Five steps from sluggish chat servers down to memory bandwidth and fragmentation limits.*

1. **Why do naive language-model servers run out of memory long before their math cores fill up?**
   Reserving fixed maximum-length slots for every active conversation leaves huge empty gaps of unused memory.
2. **Why does paging conversation memory into small blocks multiply live user capacity?**
   Each user claims only the exact small blocks needed right now and shares common prompt blocks with other users, eliminating wasted space.
3. **Why does continuous per-word grouping beat waiting for an entire batch of users to finish?**
   In fixed batches, short replies sit idle waiting for the longest reply to finish; continuous grouping swaps a new user in on the very next word step.
4. **Why does separating prompt reading from word writing prevent sudden pauses for live users?**
   One long prompt hogs compute and stalls every ongoing reply on the same chip; splitting them onto separate pools keeps word writing steady.
5. **What hard limit sits at the bottom?**
   Chip memory capacity and wire speed bound live serving: every wasted byte of conversation memory directly shrinks the number of users sharing one weight transfer.

## Where Modern Inference Engines Work — and Where They Stop
<!-- section:boundary -->
*The exact boundary between serving optimization and single-user speed limits.*

- **What Works Today:** Paged conversation memory, continuous per-word batching, prefix sharing across users, and split prompt-reading and word-writing pools.
- **Physical Reality:** When ten users share the exact same long system instruction, storing that shared prefix once in paged memory cuts memory use tenfold without changing a single output word.
- **Where This Rule Stops:** When only one private user runs a giant model on one chip, grouping cannot amortize memory transfers and raw wire speed sets the floor.
- **What Would Prove This Wrong:** If fixed contiguous pre-allocated batches served more live users per dollar at lower tail latency than paged continuous batching, memory fragmentation would not matter.

*Draft under human review.*
