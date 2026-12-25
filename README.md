# MemGist: Towards Autonomous Hybrid Memory for Large Language Models

<p align="center">
  <strong>Kaining Liu</strong><sup>1,*</sup> &nbsp;
  <strong>Wuqiang Zheng</strong><sup>2,*</sup> &nbsp;
  <strong>Xiang Yu</strong><sup>1,*</sup> &nbsp;
  <strong>Wenjie Wang</strong><sup>1,&dagger;</sup> &nbsp;
  <strong>Sunhao Dai</strong><sup>3,&dagger;</sup><br>
  <strong>Xinyu Lin</strong><sup>4</sup> &nbsp;
  <strong>Siqi Wu</strong><sup>5</sup> &nbsp;
  <strong>Yang Zhang</strong><sup>4</sup> &nbsp;
  <strong>Fuli Feng</strong><sup>1</sup> &nbsp;
  <strong>Xiangnan He</strong><sup>1,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>University of Science and Technology of China &nbsp;&middot;&nbsp;
  <sup>2</sup>Nanyang Technological University &nbsp;&middot;&nbsp;
  <sup>3</sup>Renmin University of China<br>
  <sup>4</sup>National University of Singapore &nbsp;&middot;&nbsp;
  <sup>5</sup>University of Missouri&ndash;Columbia
</p>

<p align="center">
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding authors: <code>wenjiewang96@gmail.com</code>, <code>sunhaodai@ruc.edu.cn</code>, <code>xiangnanhe@gmail.com</code></sub>
</p>

<p align="center">
  <a href="https://kainingliu.com/MemGist/"><img src="https://img.shields.io/badge/Project_Page-MemGist-1e56b0?style=flat-square" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/Technical_Report-December_2026-006e71?style=flat-square" alt="Technical Report December 2026">
  <img src="https://img.shields.io/badge/Backbone-Qwen3.5--4B-6b3fa0?style=flat-square" alt="Backbone Qwen3.5-4B">
  <img src="https://img.shields.io/badge/Code_%26_Checkpoints-Coming_Soon-b45309?style=flat-square" alt="Code & Checkpoints Coming Soon">
</p>

<p align="center">
  <img src="assets/fig1_teaser.png" alt="MemGist motivation, performance, and efficiency overview" width="100%">
</p>

## Overview

**MemGist** is a native memory architecture for large language models featuring **hybrid memory representations** and **autonomous memory management**. Instead of relying on external retrieval pipelines or lossy fixed-size latent matrices, MemGist integrates memory storage, latent recall, and on-demand verbatim lookup directly into the LLM's own forward computation:

- **Native Hybrid Memory.** During prefilling, MemGist encodes historical context into the contextualized hidden states of selected `<store>` tokens at Layers **7, 15, and 23** (0-indexed; the 8th, 16th, and 24th full-attention layers of `Qwen3.5-4B`). These latent states serve both as compact working representations on GPU and as *contextualized native indices* paired with off-GPU verbatim text spans.
- **Native Autonomous Memory Management.** Through dedicated memory tokens (`<store>`, `<recall>`, and `<recall>{...}`), the model autonomously decides what to retain before seeing future queries, when to recall latent memories into working memory during reasoning, and when to fetch exact verbatim spans via multi-layer weighted Reciprocal Rank Fusion (RRF).
- **Self-Guided Progressive Training.** Without manual memory-level annotations, a four-stage curriculum progressively teaches **(1) Latent Memory Learning**, **(2) Adaptive Memory Learning** (Gumbel-Sigmoid storage gates, soft-to-hard recall annealing, and uncertainty/deficit-guided `<recall>` supervision), **(3) Hybrid Memory Learning** (teacher-guided verbatim retrieval), and **(4) Autonomous Memory Policy Learning** (cost-aware GRPO).

## Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" alt="Overview of the MemGist architecture" width="100%">
</p>

| Dimension | Full-Context Transformer | MemGist (Ours) | Notes |
| :--- | :---: | :---: | :--- |
| **GPU Memory Storage** | $O(LTd)$ | **$O(L_m \|\mathcal{M}\| d)$** | Retains selected latent states at $L_m < L$ layers ($\|\mathcal{M}\| \ll T$); verbatim text stored off-GPU |
| **Prefill Attention** | $O(LT^2 d)$ | **$O(LTBd)$** | Linear in history length $T$ via bounded segment length $B$ |
| **Per-Token Decoding** | $O(LTd)$ | **$O(L_m \|\mathcal{W}\| d)$** | Ordinary tokens read only compact working memory $\mathcal{W}$; full bank $\mathcal{M}$ accessed only on `<recall>` |

## Main Results

Answer accuracy (%) across five long-term conversational memory benchmarks (LoCoMo Cat 1–4, LoCoMo-Plus, LongMemEval-S, PersonaMem, and PersonaMem-v2). Open-ended benchmarks are graded with DeepSeek-V4.1-Flash-1017; PersonaMem and PersonaMem-v2 evaluate 500 category-stratified multiple-choice questions by exact option matching. Among native memory architectures, **bold** marks the best score and *italic* marks the second best.

| System | Size | LoCoMo | LoCoMo-Plus | LongMemEval-S | PersonaMem | PersonaMem-v2 | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full context | 4B | 50.35 | 15.05 | 58.47 | 53.00 | 45.60 | 44.49 |
| *External memory* | | | | | | | |
| BM25 RAG | — | 36.95 | 8.65 | 59.27 | 52.00 | 41.40 | 39.65 |
| Mem0 | — | 47.62 | 25.02 | 57.40 | 55.40 | 45.60 | 46.21 |
| LightMem | — | 37.38 | 17.21 | 60.47 | 51.20 | 40.00 | 41.25 |
| *Native memory* | | | | | | | |
| $\delta$-Mem | 4B | 7.08 | 9.89 | 9.67 | 33.80 | 36.40 | 19.37 |
| Metis-4B | 4B | 3.55 | 6.65 | 9.47 | 39.80 | 23.20 | 16.53 |
| Metis-9B | 9B | 6.47 | 10.81 | 7.60 | 42.20 | 29.00 | 19.22 |
| MemT-Nano | 35B | 34.65 | 17.12 | 27.00 | *47.60* | 37.00 | 32.67 |
| MemOnce | 4B | *49.63* | *27.76* | *42.93* | 47.00 | **39.60** | *41.38* |
| **MemGist (Ours)** | **4B** | **51.39** | **32.83** | **50.80** | **50.20** | *37.20* | **44.48** |

- **#1 Native Memory, Matching Full Context:** MemGist achieves a **44.48%** 5-benchmark mean (+3.10 pts over MemOnce), matching full-context inference (44.49%) without retaining the historical KV cache.
- **Cognitive Cue Application:** On LoCoMo-Plus, MemGist (**32.83%**) outperforms both full context (15.05%) and all external memory baselines (Mem0 25.02%, LightMem 17.21%, BM25 RAG 8.65%).

## Inference Efficiency (4K–128K Context)

<p align="center">
  <img src="assets/fig5_efficiency_overview.png" alt="Inference efficiency comparison across memory architectures" width="100%">
</p>

Measured on a single NVIDIA A800 (80 GB) GPU (median over 5 runs after warmup, end-to-end through the 128th generated token):

- **38% Lower End-to-End Latency at 128K:** **11.9 s** vs. 19.1 s for full-context Transformers, 15.4 s for MemOnce, 49.5 s for Metis-4B, 277.7 s for Mem0, and **14.5 s** for vLLM full-context inference.
- **3.67&times; Decoding Speedup at 128K:** Sustains **94.1 tokens/s** vs. 25.7 tokens/s for full-context Transformers and 27.3 tokens/s for MemOnce, as ordinary tokens attend only to compact working memory and local KV cache.

## Key Mechanistic Findings

- **Predictable Scaling in Stage 1:** From 72.6M to 2.22B training tokens, latent memory gain grows by **+38.4%** (0.329 &rarr; 0.456 nats/token), fitting a logarithmic curve ($R^2 = 0.972$, +0.028 nats/token per doubling).
- **Native Contextualized Indexing:** Without external retrievers, MemGist achieves **69.71%** complete top-8 evidence coverage on LoCoMo (**68.89%** under low lexical overlap, +20.2 pts over Qwen3-Embedding-0.6B) and **61.10%** Hit@8 on LoCoMo-Plus (vs. 46.63% Contriever-MSMARCO and 3.24% BM25). Deeper layers specialize in implicit associations (Layer 7: 22.19% &rarr; Layer 15: 38.40% &rarr; Layer 23: 49.63%).
- **Long-Horizon Retention Under Continual Writing:** After appending +8,192 sentences beyond initial evidence, 4B MemGist retains **71.70%** of initially solved questions (64.64% accuracy), whereas fixed-capacity 35B MemT-Nano drops to **10.12%** retention (9.88% accuracy).
- **Adaptive Storage & Contextualized On-Demand Recall:** Retaining only 27.2% of candidates on LoCoMo and 38.3% on LongMemEval-S beats budget-matched uniform/random subsampling by **15–20 points**. On MuSiQue, autonomous `<recall>` more than doubles second-hop top-1 hits right after uncovering the intermediate clue (**16.9% &rarr; 35.4%** at Layer 15), and in controlled three-hop tests, specifying the exact subquestion raises target-evidence MRR across all hops (**0.57 &rarr; 0.65**, **0.32 &rarr; 0.39**, **0.41 &rarr; 0.59**).
- **Bidirectional Latent–Verbatim Synergy:** On LoCoMo (1,540 queries), adding verbatim recall raises Exact-detail accuracy by **+20.89 pts** (30.82% &rarr; 51.71%), while keeping latent working memory active alongside verbatim spans adds **+8.57 pts** overall (43.05% &rarr; 51.62%).

<p align="center">
  <img src="assets/fig7_pretraining_scaling.png" alt="Validation loss and memory gain scaling during Stage 1" width="76%">
</p>

## Repository & Local Preview

This repository currently hosts the static project website deployed via GitHub Pages (`.github/workflows/deploy-pages.yml`) at **[https://kainingliu.com/MemGist/](https://kainingliu.com/MemGist/)**. Training/inference code and model checkpoints will be released here soon.

To preview the project page locally:

```bash
python3 -m http.server 8000
```

## Citation

```bibtex
@article{liu2026memgist,
  title   = {MemGist: Towards Autonomous Hybrid Memory for Large Language Models},
  author  = {Kaining Liu and Wuqiang Zheng and Xiang Yu and Wenjie Wang and Sunhao Dai and Xinyu Lin and Siqi Wu and Yang Zhang and Fuli Feng and Xiangnan He},
  journal = {Technical Report},
  year    = {2026},
  url     = {https://github.com/KainingLiu/MemGist}
}
```
