# Frontier Source: Mooncake — KVCache-Centric Disaggregated Architecture (FAST 2025)

- **Primary URL:** https://arxiv.org/abs/2407.00079 (HTML: https://arxiv.org/html/2407.00079v4)
- **Code Repository:** https://github.com/kvcache-ai/Mooncake
- **Authors:** Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu (Moonshot AI & MadSys @ Tsinghua University)
- **Venue / Date:** USENIX FAST 2025 (**Best Paper Award**, February 2025); arXiv submitted June 24, 2024 (v4 September 2025)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-28-mooncake-ktransformer-1243bfbecbb0c3610bf95eac030acb2a.txt` (Guest Lecture by Mingxing Zhang, KVCache.AI, 70 slides)
- **Inspection Scope:** `selected_sections_read` (arXiv abstract, section overview & methodology + local guest lecture slides)

## Verified Core Findings & Design
1. **KVCache-Centric Disaggregation:** Serving Moonshot AI's Kimi (which supports up to 2M-character long-context inputs), Mooncake separates prefill and decode clusters and pools the underutilized **CPU, DRAM, SSD, and RDMA NICs** across GPU nodes into a cluster-wide disaggregated KV-cache store (`arXiv:2407.00079` abstract & §3).
2. **Global Conductor Scheduler:** Rather than scheduling solely on GPU compute load, Mooncake's central scheduler (`Conductor`) routes requests and places KV-cache blocks jointly to maximize prefix-cache reuse while meeting TTFT and TBT (time between tokens) SLOs.
3. **Overload-Oriented Scheduling (Early Rejection):** Unlike academic papers that assume all requests fit within cluster capacity, production LLM services experience severe traffic spikes and throttling (`llmsys-28`, p. 4). Mooncake introduces **prediction-based early rejection** so requests predicted to violate SLOs under overload are rejected before consuming prefill GPU cycles and causing cascading SLO failures across the cluster.
4. **Verified Empirical Claims:**
   - **Simulated long-context scenarios:** Up to **525% increase in throughput** (5.25×) over the baseline while adhering to latency SLOs (`arXiv:2407.00079` abstract).
   - **Production Kimi workloads:** Enables Kimi to handle **75% more requests** under real workloads (`arXiv:2407.00079` abstract).
   - **Open-source trace:** Moonshot AI released a 1-hour production request trace (arrival times, input/output token counts, remapped block hashes) evaluated with a LLaMA2-70B-shaped dummy model for reproducibility (`arXiv:2407.00079v4`).

## Evidence Boundaries
- Reproducible paper benchmarks replay anonymized production traces against a LLaMA2-70B-architecture dummy model rather than Moonshot's proprietary Kimi weights.
- A disaggregated DRAM/SSD/RDMA KV pool requires high-speed RDMA networking; on clusters without RDMA or with low prefix reuse, remote KV fetch latency can exceed local prefill recomputation time.
