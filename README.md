# CMU 11-868 — Large Language Model Systems & Inference (Signal-Desk OS Research Desk)

> **Epistemic Status:** `review_status: "draft_awaiting_meaning_review"` · `claims_allowed: false`  
> Every research survey, 5-Rung Why-Ladder + 3-Layer MML brief, evidence ledger entry, and Zero-GPU verification lab is grounded in SHA-256 pinned primary sources from [CMU 11-868 (Spring 2026, Large Language Model Systems)](https://llmsystem.github.io/llmsystem2026spring/docs/Syllabus) and verified external frontier LLM serving systems papers.

---

## Repository Highlights

- **Primary Course Sources (`raw-material/auto-ingested/`):** **35 SHA-256 pinned PDFs** extracted from CMU 11-868 (Spring 2026) — covering GPU programming & rooflines, FlashAttention (Tri Dao), vLLM (Woosuk Kwon), RadixAttention & Serving Schedulers, Disaggregated Prefill-Decode (Hao Zhang), Mooncake & KTransformers (Mingxing Zhang), LMCache (Junchen Jiang), NVIDIA Dynamo (Vikram Sharma Mailthody), MoE & Expert Parallelism, Quantization, JAX/XLA/Pallas, ZeRO, plus foundational papers (Orca OSDI '22, FlashAttention, ZeRO, TensorFlow OSDI '16, PyTorch Distributed).
- **Frontier Scan (`raw-material/frontier-sources/`):** **6 SHA-256 pinned primary frontier sources** spanning vLLM / PagedAttention (SOSP 2023), SGLang / RadixAttention (NeurIPS 2024), DistServe (OSDI 2024), Mooncake (FAST 2025 Best Paper), NVIDIA Dynamo, and EAGLE-3 Speculators (`arXiv:2503.01840`).
- **Evidence Findings Ledger (`papers/`):** [`papers/findings-ledger.json`](papers/findings-ledger.json) & [`papers/CATALOG.md`](papers/CATALOG.md) — **16 SHA-256-verified entries** (10 flagship CMU 11-868 course anchors + 6 frontier sources) mapped across 4 lenses (`course`, `academia`, `industrial_lab`, `industry`) and the 6 Fundamental Limits.
- **3-Lens Survey:** [`analysis/survey/themes-and-3-lens-survey.md`](analysis/survey/themes-and-3-lens-survey.md) (Academia, Industrial Lab, Industry Production Reality, and Gap Diagnosis across all 8 pillars).
- **8 Deep Surveys (`research/deep-surveys/`):** Evidence-pinned technical deep dives citing only verified local files.
- **8 Validated 5-Rung Why-Ladder + 3-Layer MML Briefs (`mml/`):** All 8 pass `why_ladder.py validate` (`exit 0`, everyday words first, explicit analogy breakpoints, transfer puzzles + rubrics, `claims_allowed: false`).
- **8 Deterministic Zero-GPU Verification Labs (`labs/`):** Pure Python simulations reproducing every core serving mechanism (`python3 labs/run_all_labs.py` → `data/exports/lab-verification-results.json`).
- **24 NotebookLM Podcast Kit Files (`data/exports/notebooklm/`):** 3 files per topic (`*-notebooklm-source.md`, `*-clean-writeup.md`, `*-podcast-prompt.txt`) + `INDEX.md`.
- **Interactive Signal Desk Studio:** [`site/index.html`](site/index.html) (editorial reader + ⌘K search + 16-entry filterable ledger + **LLM Serving Roofline & Prefill-Decode Disaggregation Live Toy**) and [`site/learn.html`](site/learn.html) (Active Learning Transfer-Puzzle Practice Deck + SVG Mastery Ring).

---

## 8 Thematic Pillars & Verified Lab Results

| # | Theme Slug | Fundamental Limit | Deep Survey & MML Brief | Zero-GPU Lab Highlight |
|---|---|---|---|---|
| 1 | `01-gpu-memory-roofline-and-flashattention` | `waiting_or_movement` | [Survey](research/deep-surveys/01-gpu-memory-roofline-and-flashattention.md) · [MML](mml/01-gpu-memory-roofline-and-flashattention.md) | Naive A100 FP32 matmul hits `2.48%` of peak FLOPs (`0.25` FLOP/B); tiled online-softmax FlashAttention matches exact attention to `1.94e-16` while cutting `N=4096` HBM I/O by `2.00×` |
| 2 | `02-kv-cache-and-pagedattention-vllm` | `boundary_constraint` | [Survey](research/deep-surveys/02-kv-cache-and-pagedattention-vllm.md) · [MML](mml/02-kv-cache-and-pagedattention-vllm.md) | PagedAttention lifts feasible batch size from `6` to `21` requests (`3.50×`) by cutting KV waste from `72.61%` to `1.66%`; Copy-on-Write saves `60.0%` of blocks on beam-4 decoding |
| 3 | `03-continuous-batching-and-radixattention` | `waiting_or_movement` | [Survey](research/deep-surveys/03-continuous-batching-and-radixattention.md) · [MML](mml/03-continuous-batching-and-radixattention.md) | Continuous batching lifts GPU slot utilization from `42.42%` to `84.22%` (`1.99×` fewer iterations); cache-aware RadixAttention routing raises prefix hit rate from `64.0%` to `76.0%` |
| 4 | `04-prefill-decode-disaggregation-distserve` | `feedback_or_delay` | [Survey](research/deep-surveys/04-prefill-decode-disaggregation-distserve.md) · [MML](mml/04-prefill-decode-disaggregation-distserve.md) | Under 350 ms TTFT / 35 ms TPOT SLOs on 3 GPUs, co-located batching hits `37.6 ms` P99 TPOT (`10.0%` SLO attainment) vs. 2P1D disaggregation at `23.0 ms` (`100.0%` attainment, `2.329` vs. `0.233` goodput RPS/GPU) |
| 5 | `05-distributed-kv-pools-mooncake-lmcache` | `waiting_or_movement` | [Survey](research/deep-surveys/05-distributed-kv-pools-mooncake-lmcache.md) · [MML](mml/05-distributed-kv-pools-mooncake-lmcache.md) | For a 32K-token prefix (`10.24 GB` KV), remote fetch beats local recompute (`2752.0 ms`) only above `3.75 GB/s`; `190 GB/s` RoCE cuts hit TTFT to `76.73 ms` (`35.87×`) vs. `1.25 GB/s` TCP (`0.34×`) |
| 6 | `06-speculative-decoding-and-draft-verification` | `feedback_or_delay` | [Survey](research/deep-surveys/06-speculative-decoding-and-draft-verification.md) · [MML](mml/06-speculative-decoding-and-draft-verification.md) | At acceptance `α=0.90`, `k=12` reaches `3.864×` speedup (`10.35` vs. `40.0 ms/tok`); at `α=0.30`, `k=12` slows down to `0.74×` (`54.04 ms/tok`) due to wasted draft rollout |
| 7 | `07-moe-routing-and-tensor-expert-parallelism` | `boundary_constraint` | [Survey](research/deep-surveys/07-moe-routing-and-tensor-expert-parallelism.md) · [MML](mml/07-moe-routing-and-tensor-expert-parallelism.md) | Under Zipf skew (`s=0.9`) across 16 EP ranks, the hottest expert takes `4.2×` mean load (`2.608 → 7.856 ms` layer latency); `1.25×` capacity cap cuts latency to `3.018 ms` but drops `26.69%` of tokens |
| 8 | `08-nvidia-dynamo-and-slo-goodput-economics` | `incentive_or_proxy_gap` | [Survey](research/deep-surveys/08-nvidia-dynamo-and-slo-goodput-economics.md) · [MML](mml/08-nvidia-dynamo-and-slo-goodput-economics.md) | At `10 req/s`, co-located and disaggregated serving post identical raw throughput (`23,000 tok/s`), but co-located TPOT hits `33.1 ms` (`>25 ms` SLO), inflating true cost from `$0.2899/M` to `$0.5952/M` good tokens |

---

## Reproducible Verification Commands

```bash
# 1. Validate all 8 MML + Why-Ladder packets (must exit 0; claims_allowed: false)
for f in mml/*.json; do
  python3 ../frontier-signal-atlas/engine/why_ladder.py validate "$f"
done

# 2. Run all 8 deterministic Zero-GPU verification labs
python3 labs/run_all_labs.py

# 3. Compile Signal Desk Studio reader (site/index.html & site/learn.html)
python3 scripts/build_signal_desk_reader.py

# 4. Rebuild NotebookLM podcast kits and repository packs
python3 ../frontier-signal-atlas/engine/build_repo_pack.py --target .
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each unit, a sources page with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request. The older pages stay in `site/`; the start page lists `earlier-index.html` and the pages its menu links to under "Earlier notes".

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
