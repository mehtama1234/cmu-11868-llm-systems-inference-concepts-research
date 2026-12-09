# Frontier Source: EAGLE-3 — Scaling Up Speculative Decoding via Training-Time Test

- **Primary URL:** https://arxiv.org/abs/2503.01840 (HTML: https://arxiv.org/html/2503.01840v1)
- **Code Repository:** https://github.com/SafeAILab/EAGLE
- **Authors:** Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (SafeAILab / Tsinghua / Waterloo)
- **Venue / Date:** arXiv:2503.01840 (v1 March 3, 2025; v3 April 23, 2025)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-22-llm-serving-scheduler-radixattention-dfa87a45150925256.txt` (p. 45, SpecForge speculative decoding) & `raw-material/auto-ingested/llmsys-24-vllm-woosuk-kwon-b6a0750bb310949461ba5a635a1126eb.txt` (p. 54, Async Scheduling + Spec Decoding in vLLM)
- **Inspection Scope:** `selected_sections_read` (arXiv:2503.01840 abstract, §1 contributions, & §2 preliminaries)

## Verified Core Findings & Design
1. **Why Earlier Feature-Level Speculators Plateaued:** Standard speculative sampling (Leviathan et al., 2023; Chen et al., 2023) alternates cheap drafting with parallel target-model verification to preserve the exact target output distribution (lossless acceleration). Earlier EAGLE / EAGLE-2 methods performed autoregression at the top-layer feature level, which imposed a feature-prediction constraint that caused speedup gains to saturate even when training data for the draft model was scaled up.
2. **Direct Token Prediction + Multi-Layer Feature Fusion:** EAGLE-3 abandons feature-prediction loss in favor of **direct token prediction** while fusing **low-, mid-, and high-level hidden features** from the target model rather than relying solely on the top layer.
3. **Training-Time Test:** During draft-model training, EAGLE-3 simulates multi-step autoregressive draft rollout (feeding its own predicted outputs back across steps) so the draft model adapts to test-time distribution shift across speculative lookahead steps.
4. **Verified Empirical Claims (arXiv:2503.01840):**
   - **Data Scaling Law for Speculators:** Increasing draft-model training data (e.g., ~8× more data than EAGLE) yields proportional increases in inference speedup ratio—scaling behavior absent in EAGLE-1/2.
   - **Latency Speedup (Batch Size 1):** Achieves up to **6.5× speedup ratio** across five tasks (spanning chat and reasoning models), roughly **1.4× faster than EAGLE-2**.
   - **Large-Batch Throughput:** In **SGLang**, EAGLE-3 achieves **1.38× throughput improvement at batch size 64**, and surpasses vanilla vLLM throughput up to **batch size 56**.
5. **Serving-Engine Integration (vLLM / SGLang):** Production engines (vLLM's Speculators / MRV2 GPU-native input preparation, SGLang's SpecForge) must integrate rejection sampling directly on the GPU so asynchronous CPU scheduling does not stall waiting for variable accepted-token counts (`llmsys-24`, p. 54; `llmsys-22`, p. 45).

## Evidence Boundaries
- Speculative decoding exploits unused compute headroom during memory-bandwidth-bound decode. At very large batch sizes where decode approaches the compute roofline, verifying extra draft tokens competes for Tensor Core FLOPs and speedup diminishes or reverses.
- Speedup depends on token acceptance rate, which varies by task entropy (higher on structured code/reasoning continuations, lower on high-temperature creative sampling).
