# MemGist: Towards Autonomous Hybrid Memory for Large Language Models

<p align="center">
  <strong>Kaining Liu</strong><sup>1</sup> &nbsp;
  <strong>Wuqiang Zheng</strong><sup>2</sup> &nbsp;
  <strong>Xiang Yu</strong><sup>1</sup> &nbsp;
  <strong>Wenjie Wang</strong><sup>1,&dagger;</sup> &nbsp;
  <strong>Sunhao Dai</strong><sup>&dagger;</sup><br>
  <strong>Xinyu Lin</strong><sup>3</sup> &nbsp;
  <strong>Siqi Wu</strong><sup>4</sup> &nbsp;
  <strong>Yang Zhang</strong><sup>3</sup> &nbsp;
  <strong>Fuli Feng</strong><sup>1</sup> &nbsp;
  <strong>Xiangnan He</strong><sup>1,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>University of Science and Technology of China &nbsp;&middot;&nbsp;
  <sup>2</sup>Nanyang Technological University &nbsp;&middot;&nbsp;
  <sup>3</sup>National University of Singapore &nbsp;&middot;&nbsp;
  <sup>4</sup>University of Missouri&ndash;Columbia
</p>

<p align="center">
  <sub><sup>&dagger;</sup>Corresponding authors: <code>wenjiewang96@gmail.com</code>, <code>sunhaodai@gmail.com</code>, <code>xiangnanhe@gmail.com</code></sub>
</p>

<p align="center">
  <a href="https://kainingliu.com/MemGist/"><img src="https://img.shields.io/badge/Project_Page-MemGist-1e56b0?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.45943"><img src="https://img.shields.io/badge/arXiv-2612.45943-b31b1b?style=flat-square" alt="arXiv:2612.45943"></a>
  <a href="https://arxiv.org/pdf/2612.45943"><img src="https://img.shields.io/badge/Paper-PDF-006e71?style=flat-square" alt="Paper (PDF)"></a>
  <img src="https://img.shields.io/badge/Backbone-Qwen3.5--4B-6b3fa0?style=flat-square" alt="Backbone Qwen3.5-4B">
  <img src="https://img.shields.io/badge/Code_%26_Checkpoints-Coming_Soon-b45309?style=flat-square" alt="Code & Checkpoints Coming Soon">
</p>

<p align="center">
  <img src="assets/fig1_teaser.png" alt="MemGist motivation, performance, and efficiency overview" width="100%">
</p>

## Overview

**MemGist** is a native memory architecture for large language models. It pairs compact latent representations with their original text. The model decides what to store, when to recall a memory and when to retrieve the exact wording. At 128K tokens, it decodes **3.66×** as fast as the full KV cache baseline (94.1 vs. 25.7 tokens/s).

- **Native Hybrid Memory.** During prefilling, MemGist encodes historical context into the contextualized hidden states of selected `<store>` tokens at Layers **7, 15, and 23** of `Qwen3.5-4B`. These latent states serve both as compact working representations on GPU and as *contextualized native indices* paired with off-GPU verbatim text spans.
- **Native Autonomous Memory Management.** Through dedicated memory tokens (`<store>`, `<recall>`, and `<recall>{...}`), the model autonomously decides what to retain before seeing future queries, when to recall latent memories into working memory during reasoning, and when to fetch exact verbatim spans via multi-layer weighted Reciprocal Rank Fusion (RRF).
- **Self-Guided Progressive Training.** Without manual memory-level annotations, a four-stage curriculum progressively teaches **(1) Latent Memory Learning**, **(2) Adaptive Memory Learning** (Gumbel-Sigmoid storage gates, soft-to-hard recall annealing, and uncertainty/deficit-guided `<recall>` supervision), **(3) Hybrid Memory Learning** (teacher-guided verbatim retrieval), and **(4) Autonomous Memory Policy Learning** (online GRPO with budgets for latent recalls, verbatim retrievals and reasoning tokens).

## Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" alt="Overview of the MemGist architecture" width="100%">
</p>

| Dimension | Full-Context Transformer | MemGist (Ours) | Notes |
| :--- | :---: | :---: | :--- |
| **GPU Memory Storage** | $O(LTd)$ | **$O(L_m \|\mathcal{M}\| d)$** | Retains selected latent states at $L_m < L$ layers ($\|\mathcal{M}\| \ll T$); verbatim text stored off-GPU |
| **Prefill Attention** | $O(LT^2 d)$ | **$O(LTCd)$** | Linear in history length $T$ via bounded segment length $C$ |
| **Per-Token Decoding** | $O(LTd)$ | **$O(L_m \|\mathcal{W}\| d)$** | Ordinary tokens read only compact working memory $\mathcal{W}$; full bank $\mathcal{M}$ accessed only on `<recall>` |

## Training

Stages 1 and 2 use 67,912 distinct histories totaling 1.28 billion tokens. Stage 3 uses 11,890 demonstrations. Stage 4 uses 19,972 questions for online GRPO. The main evaluation uses Stage 4, step 150. [Training configurations and data](https://kainingliu.com/MemGist/#training)

## Main Results

Table 1 reports answer accuracy (%) across five long-term conversational memory benchmarks (LoCoMo Cat 1–4, LoCoMo-Plus, LongMemEval-S, PersonaMem, and PersonaMem-v2). DeepSeek-V4.1-Flash-1017 grades open-ended answers. PersonaMem and PersonaMem-v2 each use exact option matching on 500 category-stratified multiple-choice questions. MemGist uses up to 3,584 reasoning tokens and 512 answer tokens. Baselines use their default direct-answer settings. Among native memory architectures, **bold** marks the best score and *italic* marks the second best.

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
| MemT-Nano | 35B | 34.65 | 17.12 | 27.00 | *47.60* | *37.00* | 32.67 |
| MemOnce | 4B | *49.63* | *27.76* | *42.93* | 47.00 | **39.60** | *41.38* |
| **MemGist (Ours)** | **4B** | **51.39** | **32.83** | **50.80** | **50.20** | *37.00* | **44.44** |

- **Main evaluation.** MemGist leads native memory methods on four of five benchmarks, averaging **44.44%** (+3.06 percentage points over MemOnce). Full context scores 44.49% with thinking disabled.
- **Matched reasoning budgets.** With thinking enabled and the same token limits for all models in [Appendix Table 11](https://arxiv.org/pdf/2612.45943#page=30), MemGist still leads native memory methods at **44.44%**, followed by MemOnce at 42.47%. Full context reaches 51.16%.
- **Cognitive Cue Application:** On LoCoMo-Plus, MemGist (**32.83%**) outperforms both full context (15.05%) and all external memory baselines (Mem0 25.02%, LightMem 17.21%, BM25 RAG 8.65%).

## Inference Efficiency (4K–128K Context)

<p align="center">
  <img src="assets/fig5_efficiency_overview.png" alt="Inference efficiency comparison across memory architectures" width="100%">
</p>

Measured on a single NVIDIA A800 (80 GB) GPU (median over 5 runs after warmup, end-to-end through the 128th generated token):

- **38% Lower End-to-End Latency at 128K:** **11.9 s** vs. 19.1 s for full-context Transformers, 15.4 s for MemOnce, 49.5 s for Metis-4B, 277.7 s for Mem0, and **14.5 s** for vLLM full-context inference.
- **Decoding throughput at 128K.** MemGist sustains **94.1 tokens/s** vs. 25.7 tokens/s for full-context Transformers, 27.3 tokens/s for MemOnce and 91.0 tokens/s for full-context vLLM.

## Key Mechanistic Findings

- **Predictable Scaling in Stage 1:** From 72.6M to 2.22B training tokens, latent memory gain grows by **+38.4%** (0.329 &rarr; 0.456 nats/token), fitting a logarithmic curve ($R^2 = 0.972$, +0.028 nats/token per doubling).
- **Contextualized retrieval.** MemGist retrieves all required evidence in the top eight utterances for **68.89%** of LoCoMo questions and **68.33%** of low-overlap questions. On LoCoMo-Plus, layers 7, 15 and 23 achieve 43.89%, 57.11% and 56.61% Hit@8 individually. Combined, they reach **61.10%**.
- **Long-term retention.** After an average of 159K additional tokens, MemGist retains **71.70%** of the 682 initial successes shared with MemT-Nano, which retains **10.12%**.
- **Adaptive storage.** In the [storage experiment](https://arxiv.org/pdf/2612.45943#page=16), MemGist keeps **21.92%** of candidate memory pairs on LoCoMo and **27.04%** on LongMemEval-S, achieving 51.69% and 50.80% accuracy. At the same storage budget, it beats uniform and random sampling by **20.80–24.33 percentage points**. Storing every pair yields 54.03% and 55.40% accuracy, respectively.
- **Recall during reasoning.** On 432 two-hop MuSiQue questions, Layer 15 Recall@1 for second-hop evidence rises from **16.9% to 35.4%** around the first correct intermediate answer. In a controlled test on 568 three-hop questions, a specific subquestion improves target-evidence MRR at each hop (0.57 to 0.65, 0.32 to 0.39, and 0.41 to 0.59).
- **Latent memory and verbatim retrieval.** In a LoCoMo ablation with one judgment per response (1,540 queries), adding verbatim retrieval raises accuracy on exact details by **20.89 points** (30.82% to 51.71%). Keeping latent working memory active alongside retrieved text improves overall accuracy by **8.57 points** (43.05% to 51.62%).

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

If you use MemGist in your research, please cite [our paper on arXiv](https://arxiv.org/abs/2612.45943) (submitted 29 December 2026). A [local copy of v1](MemGist.pdf) is also available.

```bibtex
@misc{liu2026memgistautonomoushybridmemory,
  title={MemGist: Towards Autonomous Hybrid Memory for Large Language Models},
  author={Kaining Liu and Wuqiang Zheng and Xiang Yu and Wenjie Wang and Sunhao Dai and
          Xinyu Lin and Siqi Wu and Yang Zhang and Fuli Feng and Xiangnan He},
  year={2026},
  eprint={2612.45943},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.45943},
}
```
