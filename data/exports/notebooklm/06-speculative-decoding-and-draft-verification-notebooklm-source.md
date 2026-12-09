# cmu-11868-llm-systems-inference-concepts-research — Speculative Decoding and Draft Verification

# Deep Survey 06: Speculative Decoding and Draft Verification

> **Domain:** `cmu-11868-llm-systems-inference-concepts-research`  
> **Slug:** `06-speculative-decoding-and-draft-verification`  
> **Fundamental Limit:** `feedback_or_delay`  
> **Verification Lab:** `labs/lab06_speculative_decoding_verification.py`

## 1. Provenance & Evidence Pinning

| Role | Local File | SHA-256 | Inspection Scope |
| --- | --- | --- | --- |
| Primary (Decoding, Speculative Decoding, EAGLE) | `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt` | `c97fc01286e4c3a05332fb378cb71c86f059d6405e786c919e9cb0da93b27d6e` | `complete_source_read` (Pages 1–54 of 54) |
| Supporting (Autoregressive Decode Memory-Bound Context) | `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` | `1252b2cc96dadab0430db0b19d6c1ebbf6c96b987c6d12da75be13204c9f048e` | `complete_source_read` (Pages 17, 22) |

## 2. Executive Thesis

Autoregressive LLM decoding is bottlenecked by a **sequential feedback dependency**: each output token `x_{n+t+1}` depends on the previous token `x_{n+t}` (`llmsys-26-dynamo`, Page 17; `llmsys-09-decoding`, Page 20). Generating `N` tokens requires `N` serial forward passes of the full target model, where each pass streams the entire model weight matrix from GPU HBM as a memory-bound matrix-vector product (`GEMV`, `llmsys-26-dynamo`, Page 22), taking up to hundreds of milliseconds per token (`llmsys-09-decoding`, Page 20).

**Speculative decoding** breaks this **`feedback_or_delay`** bottleneck by decoupling *token guessing* from *token verification*. A fast, lightweight **draft model** proposes `N` candidate tokens (`y_{1:k}`) sequentially at low cost, and the large **target model** evaluates all `N` candidate tokens in **a single parallel forward pass** using causal attention (`llmsys-09-decoding`, Pages 22–37). **EAGLE** pushes this further by predicting the target LLM's **final-layer hidden features** rather than raw tokens—reusing the target model's own embedding table and LM head—and verifying branching candidate trees in one pass via a **tree attention mask** (`llmsys-09-decoding`, Pages 44–51).

## 3. First-Principles Mechanism & Architecture

### 3.1 Why Verification Is Faster Than Generation
From `llmsys-09-decoding` (Pages 35–37):
- **Standard Autoregressive Generation:** Producing `N` tokens requires `N` sequential forward passes through the target model. Because each pass processes only 1 token per sequence, GPU arithmetic units sit underutilized while waiting on memory reads of the model weights.
- **Parallel Verification:** Given a drafted sequence `y_1, ..., y_N`, causal attention computes the target model's conditional likelihood `f_target(· | x, y_{1:i-1})` for **all `N` positions simultaneously in one forward pass**. Because the GPU weights are loaded once and amortized across `N` tokens, validating `N` tokens takes nearly the same wall-clock time as generating 1 token in the memory-bound regime.

### 3.2 Draft-Verify-Fallback Loop and Quality Preservation
From `llmsys-09-decoding` (Pages 22–38, 41–42):
1. **Drafting:** The small draft model generates `N` draft tokens autoregressively: `y_{1:k} ~ f_draft(· | x)` (common choices: `N = 4` or `N = 8`, Page 41).
2. **Parallel Validation:** The target model runs one forward pass over `x` concatenated with `y_{1:k}`, computing `f_target(· | x, y_{1:i-1})` for each position `i`.
3. **Acceptance Criterion:** In the lecture's Top-K validation formulation (Pages 31–32, 38), a draft token `y_i` is accepted if `y_i ∈ TopK(f_target(· | x, y_{1:i-1}))` (and in standard lossless speculative sampling, via rejection sampling matching the exact target distribution).
4. **Fallback on Rejection:** At the first rejected token, all subsequent draft tokens are discarded and the target model emits the corrected token from the last accepted position (`Pages 33–34`).

### 3.3 The `N` (Draft Length) and Alignment Tradeoff
From `llmsys-09-decoding` (Pages 41–42):
- **Pros of larger `N`:** Higher theoretical maximum tokens accepted per target verification pass.
- **Cons of larger `N`:** Higher probability of encountering a rejection (wasting drafted work), higher cost of a rejection, more softmax computations over the vocabulary (potential memory bottleneck), and longer stall intervals for real-time interactive chat.
- **Draft-Target Alignment:** Speedup depends critically on low rejection rates. Pairing models from the **same model family** improves alignment and raises acceptance probability `α` (`Page 42`).

### 3.4 EAGLE: Feature-Level Drafting and Tree Attention
From `llmsys-09-decoding` (Pages 44–51, 54):
- **Key Observation (Page 44):** Predicting the target LLM's **next final-layer feature** `f_{i+1}` is simpler and more regular than predicting raw discrete tokens directly.
- **Architecture (Pages 45–46):** Uses a single lightweight Transformer layer conditioned on both previous final-layer features `F_{1:i}` and shifted token embeddings `T_{2:i+1}` (needed because the sampled discrete token strongly shifts the next feature—e.g., `"begin"` cannot follow `"I am"`, Page 46), while reusing the target model's frozen embedding and LM head.
- **Tree Attention Verification (Page 47):** Multiple branching draft continuations are flattened into one input sequence with a **tree-shaped attention mask**, allowing the target model to verify an entire candidate tree in a single forward pass.
- **Training Objective (Pages 48–49):** Joint autoregressive loss `L = L_reg + w_cls · L_cls`, combining Smooth L1 regression on final-layer features (`L_reg`) with cross-entropy (`L_cls`) between target and predicted token distributions after the frozen `LM_head`.
- **Successors (Page 51):** **EAGLE-2** dynamically prunes low-confidence tree branches; **EAGLE-3** scales the drafting method to larger training datasets.

## 4. Verified Quantitative & Structural Evidence (From Local Sources)

| Aspect | Verified Fact from Course Lecture | Exact Slide Citation |
| --- | --- | --- |
| Sequential decode latency | Autoregressive decoding generates 1 token at a time; each token can take `100s of milliseconds` | `llmsys-09-decoding`, Page 20 |
| Decode bottleneck | KV caching turns prefill `GEMM` (compute-bound) into decode `GEMV` (memory-bound) | `llmsys-26-dynamo`, Page 22 |
| Typical draft horizon | Popular draft lengths are `N = 4, 8` | `llmsys-09-decoding`, Page 41 |
| Draft-target pairing | Models from the same family typically show higher alignment and lower rejection rates | `llmsys-09-decoding`, Page 42 |
| EAGLE drafting unit | Single Transformer layer reusing target embedding + LM head, trained with `L = L_reg + w_cls * L_cls` | `llmsys-09-decoding`, Pages 45, 48–49 |
| EAGLE extensions | EAGLE-2 prunes low-confidence tree tokens; EAGLE-3 scales training data | `llmsys-09-decoding`, Page 51 |

## 5. Failure Modes & Operational Boundaries

1. **Low Acceptance Rate (`α` Collapse):** When the draft model is poorly aligned with the target model (e.g., mismatched domain, high sampling temperature, or different model family), almost every draft token is rejected. The system pays the draft overhead *plus* a full target pass to emit just 1 token, making it **slower** than standard autoregressive decoding (`llmsys-09-decoding`, Page 42).
2. **Compute-Bound Large Batches:** Speculative decoding relies on idle GPU compute during memory-bound low-batch decoding. When batch sizes are already large enough to saturate Tensor Cores, verifying `N` extra tokens per request increases target verification latency linearly instead of being "free," erasing the speedup.
3. **Excessive Draft Length `N`:** Pushing `N` too high increases wasted draft steps, vocabulary softmax memory overhead, and inter-token stall jitter for streaming chat (`llmsys-09-decoding`, Page 41).

## 6. Verification Lab Link

`labs/lab06_speculative_decoding_verification.py` deterministically computes expected accepted tokens per step `E[tokens] = (1 - α^{k+1}) / (1 - α)`, step time `k·c_draft + t_verify(k)`, and net speedup over memory-bound autoregressive decoding across draft lengths `k ∈ {1, 2, 4, 8, 12}` and acceptance rates `α ∈ [0.3, 0.9]`, demonstrating both the optimal `k` peak and the slowdown failure region.

---

# Speculative Decoding and Draft Verification

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** draft, check, guess, wait, match

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a slow, careful expert write a page much faster without lowering quality when every word depends on the word before it?

Instead of making the slow expert write one word at a time, a fast helper writes a short draft of several words ahead. The expert can check the whole draft in one quick pass, cutting the wait whenever the helper guesses well. This trick fails if the helper rarely makes a match, because the expert must throw away the guesses and pay for both steps.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** Speculative decoding pairs a small, fast draft model (or a lightweight EAGLE feature-prediction head with tree attention) that proposes k candidate tokens sequentially with a large target LLM that validates all k tokens in a single parallel forward pass.
2. **Why it helps:** In low-batch autoregressive decoding, the target GPU is memory-bandwidth bound when reading weights for one token at a time; causal attention lets one weight load score k drafted tokens simultaneously, turning k sequential target passes into one.
3. **Why that matters:** Autoregressive generation forces a strict step-by-step feedback loop where token t+1 cannot start until token t finishes; parallel verification amortizes that serial delay across multiple accepted tokens per target pass.
4. **Simple picture:** A junior editor quickly sketches the next five words of a sentence so a senior editor can approve all five in a single glance, stepping in to rewrite only from the first word that disagrees.
5. **What would disprove it:** If the draft-target acceptance rate drops so low that expected accepted tokens per step no longer exceed (k * draft_time + verify_time) / baseline_token_time—or if the target GPU is already compute-bound at large batch sizes—speculative decoding becomes slower than standard autoregressive decoding.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A fast typist drafts a short reply email for a busy executive who can read and sign off on five lines in the same time it takes to dictate one line.
- **Where the analogy breaks:** An executive can edit a single bad word in the middle of a paragraph and keep the rest, whereas causal language generation must discard every drafted token after the first rejected token because all later probabilities depended on the rejected prefix.
- **Boundary / counterexample:** When draft-target alignment is poor (low acceptance rate), draft length k is set too high, or large batch sizes already saturate GPU compute during verification, speculative decoding adds overhead without net speedup.
- **Transfer puzzle:** A bank compliance officer takes 10 minutes to open a client's massive file cabinet and can check either 1 transaction or 6 pre-filled transactions during that same 10-minute opening. A clerk takes 1 minute per transaction to pre-fill forms, but on a new foreign market the clerk's forms are rejected 80% of the time. *Should the bank ask the clerk to pre-fill 6 forms ahead on the new foreign market, and what happens if they do?*
  - *Strong answer:* Predicts pre-filling 6 forms will slow down throughput (6 minutes of clerk work plus 10 minutes of review yields barely over 1 approved form on average due to 80% rejection); shortening the draft horizon or training a better-aligned clerk fixes it.
  - *Common misconception:* Believes pre-filling more forms (larger k) always speeds up the compliance officer regardless of rejection rate.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Speculative Decoding (Draft-and-Verify)** (letting a fast helper write a short draft that the large model checks in one parallel pass), **Draft Length (N or k)** (number of guessed words the helper writes ahead before each check), **Acceptance Rate (alpha)** (chance that a guessed word matches what the target model approves), **EAGLE (Feature-Level Drafting + Tree Attention)** (a tiny draft layer that guesses the target model's final-layer features and checks branching guesses in one pass)
- **Source:** `raw-material/auto-ingested/llmsys-09-decoding-cac2cd9402765ff5e6c24f7baffd321c.txt` (SHA-256: `c97fc01286e4c3a0…`)
- **What proof does not establish:** Lecture slides establish the mechanism, typical N=4 or 8 choices, same-family alignment heuristic, and EAGLE feature/tree formulation, but do not provide a universal acceptance rate across all domains, temperatures, or saturated high-batch serving clusters.
