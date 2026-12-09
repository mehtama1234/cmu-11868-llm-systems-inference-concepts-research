# Frontier Source: DistServe — Disaggregated Prefill & Decode (OSDI 2024)

- **Primary URL:** https://arxiv.org/abs/2401.09670 (USENIX OSDI'24: https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)
- **Code Repository:** https://github.com/LLMServe/DistServe
- **Authors:** Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang (Peking University, UCSD, ByteDance)
- **Venue / Date:** 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 2024), July 2024 (arXiv submitted January 18, 2024)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-29-disaggregating-prefill-decode-hao-zhang-c0e55139d20512.txt` (Guest Lecture by Hao Zhang, 68 slides)
- **Inspection Scope:** `selected_sections_read` (arXiv abstract & §3–4 excerpts + complete local guest lecture slides)

## Verified Core Findings & Design
1. **Throughput vs. Goodput:** LLM applications enforce dual phase-specific Service Level Objectives (SLOs): **TTFT** (Time to First Token, dominated by prefill) and **TPOT** (Time Per Output Token, dominated by decode). A system with high raw throughput (e.g., 10 req/s) can have low **goodput** (e.g., 3 req/s meeting both TTFT and TPOT SLOs; `llmsys-29`, p. 31–34).
2. **Two Structural Flaws of Prefill-Decode Colocation:**
   - **Prefill-Decode Interference:** Prefill is compute-bound (large GEMMs; a single prompt saturates GPU compute), whereas decode is memory-bandwidth-bound (GEMV; requires large batch sizes to utilize compute). Colocating them via continuous batching causes incoming prefills to stall ongoing decode steps (spiking TPOT) and ongoing decodes to delay prefills (spiking TTFT) (`llmsys-29`, p. 36–38).
   - **Coupled Parallelism:** Colocation forces both phases to share one parallelism plan (TP/PP/DP) and GPU allocation, causing over-provisioning to satisfy the stricter SLO (`llmsys-29`, p. 39–40).
3. **Disaggregated Architecture & Bandwidth-Aware Placement:** DistServe assigns prefill and decoding to separate GPU instances, each with its own copy of model weights and tailored parallelism strategy (e.g., 2P1D or general `xPyD` ratios). After prefill computes the initial KV cache and first token, it migrates the KV cache layer-by-layer to a decode instance.
   - **High-bandwidth clusters (InfiniBand):** Optimize prefill and decode parallelism independently and replicate to match traffic (`llmsys-29`, p. 52).
   - **Low-bandwidth clusters (intra-node NVLink):** Co-locate matching pipeline stages of prefill and decode instances on the same node so KV cache transfer stays over NVLink (`llmsys-29`, p. 53). On a 175B model on A100 GPUs, even PCIe KV transfer latency is smaller than one decode step, and NVLink is faster still (`llmsys-29`, p. 55).
4. **Verified Empirical Claims:**
   - **arXiv:2401.09670 abstract:** DistServe serves up to **7.4× more requests** or **12.6× tighter SLOs** while staying within latency constraints for **>90% of requests**.
   - **CMU 11-868 Lecture 29 (`llmsys-29`, p. 56):** **2.0×–4.48×** higher per-GPU goodput vs. vanilla vLLM across workloads (Chatbot: **2.0–3.4×**, Code Completion: **3.2×**, Summarization: **4.5×**).
5. **Industry Adoption:** Adopted in large-scale deployments including ByteDance, Google, DeepSeek-V3 (which combines disaggregation with distinct parallelisms: e.g., 4 TP/SP + 8 DP + 32 EP on prefill vs. 4 TP/SP + DP80 + EP320 on decode; `llmsys-29`, p. 58, 66), and NVIDIA Dynamo.

## Evidence Boundaries
- Disaggregation requires duplicating model weights across separate prefill and decode pools; on small clusters (1–2 GPUs) or lightly loaded short-prompt traffic, weight duplication and KV transfer overhead can outweigh interference savings.
- Static `xPyD` ratios can underutilize one pool when prompt-to-output length ratios shift sharply over time unless paired with dynamic autoscaling/rebalancing.
