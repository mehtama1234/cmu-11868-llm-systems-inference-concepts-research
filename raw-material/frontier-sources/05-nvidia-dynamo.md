# Frontier Source: NVIDIA Dynamo — Datacenter-Scale Distributed Inference Framework

- **Primary URL:** https://github.com/ai-dynamo/dynamo
- **Official Documentation & Blogs:**
  - https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/ (March 18, 2025)
  - https://developer.nvidia.com/blog/nvidia-dynamo-1-production-ready/ (March 16, 2026)
  - https://docs.nvidia.com/dynamo/kubernetes/disaggregated-serving/overview (December 2026)
- **Local Course Anchor:** `raw-material/auto-ingested/llmsys-26-dynamo-vikram-mailthody-0ddbeb69382d5c168b6d4636a82185.txt` (Guest Lecture by Vikram Sharma Mailthody, NVIDIA Research, 46 slides)
- **Inspection Scope:** `selected_sections_read` (official NVIDIA Dynamo GitHub/docs/blog excerpts + local guest lecture slides)

## Verified Core Findings & Design
1. **Coordination Layer Across Inference Engines:** NVIDIA Dynamo (Apache 2.0 open-source) is a datacenter-scale distributed inference orchestration framework that sits in front of model execution engines (**vLLM, SGLang, TensorRT-LLM**) to coordinate multi-node, multi-GPU serving.
2. **Four Core Architectural Components:**
   - **Disaggregated Prefill & Decode Serving:** Separates prefill workers and decode workers into independent GPU pools so TTFT and ITL/TPOT can be tuned and scaled independently (`llmsys-26`, p. 3; Dynamo Kubernetes docs).
   - **KV-Cache-Aware Smart Router:** Routes incoming requests to workers holding the longest matching cached prefix while accounting for live worker load, avoiding redundant prefill recomputation.
   - **Dynamo Planner:** Dynamically scales and rebalances prefill vs. decode GPU worker pools in response to shifting traffic patterns and latency SLOs.
   - **NIXL (NVIDIA Inference Transfer Library) & KV Cache Block Manager:** Provides high-throughput, low-latency asynchronous KV-cache transfer across heterogeneous memory tiers (GPU HBM, host DRAM, NVMe SSD, and remote nodes over NVLink/RDMA).
3. **Production Context & Trade-offs:**
   - Designed for large multi-node "AI factory" deployments and long-output reasoning models where KV-cache management, fault tolerance, and load balancing dominate cluster economics (`llmsys-26`, p. 3).
   - Note from community/vLLM documentation comparisons: disaggregated prefill does not automatically raise raw throughput on small single-node setups; its primary value is independent TTFT/ITL SLO control and tail-latency isolation at multi-node scale, especially on prefill-heavy or long-context traffic.

## Evidence Boundaries
- Vendor-reported speedup multipliers in NVIDIA promotional blogs are workload- and hardware-specific (e.g., Hopper/Blackwell multi-node setups with specific prompt/output ratios) and should be treated as vendor-reported until reproduced on target workloads.
- Dynamo is a distributed coordination plane, not a standalone single-GPU model runner; its complexity is justified only when orchestrating multiple workers/nodes.
