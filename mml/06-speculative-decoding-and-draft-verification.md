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
