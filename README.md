<h1 align="center">PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition</h1>

<p align="center">
  Accepted to <strong>AAAI 2027</strong> (AAAI '27), Montréal, Québec, Canada
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.10826">
    <img src="https://img.shields.io/badge/paper-arXiv-red" alt="Paper" height="20">
  </a>
</p>

This repository implements **PLD-Prune**, a two-stage training-free framework for efficient visual token reduction in Vision-Language Models. By combining **Spatial Anchoring with Local-Evidence Closure** at the vision encoder stage and **Layer-Local Pseudo-Label Pruning** within decoder layers, PLD-Prune significantly reduces computational cost while maintaining model performance.

## Overview

PLD-Prune reduces visual tokens through two independent and composable stages:

1. **VE-Stage Token Selection**: At the vision encoder output, combines two complementary selection strategies:
   - **Salient Region Anchoring**: Partition the image grid into regions, compute region-level saliency from shallow VE layer attention, and select top-K tokens within each region proportional to region saliency to ensure spatial coverage.
   - **Diverse Evidence Complementation**: Use deep VE layer attention and feature novelty scores to identify tokens that provide complementary global evidence, selecting those most distinct from the anchor set.
   The combined selection maintains both spatial faithfulness and feature diversity.

2. **LLM-Stage Pseudo-Label Pruning**: At designated decoder layers, generate layer-local pseudo-labels by passing intermediate outputs through the final LM head. Score each visual token by decomposing its contribution to these predictions, then select tokens based on their saliency rankings. No backward pass required.

The two stages compose freely and can be used independently or together.

## Project Structure

```
llava/
├── model/
│   ├── spatial_anchor.py              # Stage 1: Spatial Anchoring (fixed grid)
│   ├── llava_arch.py                   # Vision encoder integration
│   ├── language_model/
│   │   └── llava_llama_x.py            # Stage 2: Layer-local pseudo-label pruning
│   └── multimodal_encoder/
│       └── clip_encoder.py             # CLIP encoder with anchor support
└── eval/
    ├── model_vqa_loader.py             # Main evaluation entry
    ├── model_vqa_mmbench.py            # MMBench evaluation
    └── model_vqa_science.py            # ScienceQA evaluation

qwen/
├── model/
│   ├── spatial_anchor_qwen.py          # Stage 1: Spatial Anchoring (dynamic grid)
│   ├── qwen2_5_vl_custom.py            # Qwen2.5-VL with both stages
│   └── qwen3_vl_custom.py              # Qwen3-VL with both stages
└── eval/
    └── model_vqa_loader.py             # Evaluation entry for Qwen

internvl3_5/
├── model/
│   └── internvl3_5_custom.py           # InternVL3.5 with both stages
└── eval/
    └── model_vqa_loader.py             # Evaluation entry for InternVL

scripts/
├── llava/
│   ├── eval_llava.sh                   # LLaVA evaluation wrapper
│   ├── run_full_sweep.sh               # Multi-config sweep for LLaVA-1.5
│   └── run_full_sweep_next.sh          # Multi-config sweep for LLaVA-NeXT
├── qwen/
│   ├── eval_qwen.sh                    # Qwen evaluation wrapper
│   └── run_full_sweep_qwen.sh          # Multi-config sweep for Qwen
└── internvl3_5/
    └── eval_internvl.sh                # InternVL evaluation wrapper
```

## Quick Start

### Prerequisites

1. Python 3.10+
2. PyTorch 2.1.2+
3. CUDA 12.1+
4. Flash Attention (optional, recommended)

### Installation

**For LLaVA-1.5 / LLaVA-NeXT:**

```bash
git clone https://github.com/ShuaiLyu0110/PLD-Prune.git pld-prune
cd pld-prune
conda create -n pld_prune python=3.10 -y
conda activate pld_prune
pip install -e .
pip install flash-attn --no-build-isolation  # optional but recommended
```

**For Qwen2.5-VL / Qwen3-VL:**

```bash
conda create -n pld_prune_qwen python=3.10 -y
conda activate pld_prune_qwen
pip install transformers==4.55.4
pip install flash-attn --no-build-isolation  # optional but recommended
pip install -e .
```

**For InternVL3.5:**

```bash
conda activate pld_prune  # can share environment with LLaVA
pip install -e .
```

**Note on Evaluation Framework:**
This repository includes standalone evaluation scripts that work independently. While our paper uses lmms-eval as the evaluation framework, you do not need to install it to reproduce our results. The provided scripts in `llava/eval/`, `qwen/eval/`, and `internvl3_5/eval/` handle all evaluation logic.

### Evaluation

**LLaVA-1.5-7B on MME (VE-stage: 96 anchors, LLM-stage: layer 15, keep 36):**

```bash
bash scripts/llava/eval_llava.sh \
    -g 0 -b mme \
    -m /path/to/llava-v1.5-7b \
    -v 96 -a -r 17.8 \
    -l '[15]' -t '[36]'
```

**LLaVA-NeXT-7B on MME (VE-stage: 288 anchors, LLM-stage: layer 15, keep 160):**

```bash
bash scripts/llava/eval_llava.sh \
    -g 0 -b mme \
    -m /path/to/llava-v1.6-vicuna-7b \
    -v 288 -a -r 17.8 \
    -l '[15]' -t '[160]'
```

**Qwen2.5-VL-7B on MME (VE-stage: 16.8% ratio, LLM-stage: layer 15, 27.1% ratio):**

```bash
bash scripts/qwen/eval_qwen.sh \
    -g 0 -b mme \
    -m /path/to/Qwen2.5-VL-7B-Instruct \
    -R 0.168 -a -r 0.8 \
    -l '[15]' -t '[0.271]'
```

**Qwen3-VL-8B on MME (VE-stage: 25% ratio, LLM-stage: layer 17, 33% ratio):**

```bash
bash scripts/qwen/eval_qwen.sh \
    -g 0 -b mme \
    -m /path/to/Qwen3-VL-8B-Instruct \
    -R 0.25 -a -r 0.8 \
    -l '[17]' -t '[0.33]'
```

**InternVL3.5-8B on MME (VE-stage: 20% ratio, LLM-stage: layer 16, 30% ratio):**

```bash
bash scripts/internvl3_5/eval_internvl.sh \
    -g 0 -b mme \
    -m /path/to/InternVL3.5-8B \
    -R 0.20 -a -r 0.8 \
    -l '[16]' -t '[0.30]'
```

### Key Configuration

**LLaVA Parameters:**

| Parameter | Description                               | Example    |
| --------- | ----------------------------------------- | ---------- |
| `-g`      | GPU device ID                             | `0`        |
| `-b`      | Benchmark (mme, mmbench, scienceqa, etc.) | `mme`      |
| `-m`      | Model checkpoint path                     | `/path/to` |
| `-v`      | VE-stage anchor budget (absolute count)   | `96`       |
| `-a`      | Enable VE-stage Spatial Anchoring         | flag       |
| `-r`      | Locality radius in pixels                 | `17.8`     |
| `-l`      | LLM pruning layers (Python list)          | `'[15]'`   |
| `-t`      | Tokens to keep per layer (absolute)       | `'[36]'`   |

**Qwen Parameters:**

| Parameter | Description                                 | Example      |
| --------- | ------------------------------------------- | ------------ |
| `-R`      | VE-stage keep ratio (uppercase R for ratio) | `0.168`      |
| `-r`      | Locality radius ratio (of grid diagonal)    | `0.8`        |
| `-t`      | Token keep ratios per layer                 | `'[0.271]'`  |

### Data Preparation

Download benchmark datasets following the LLaVA evaluation guide. Expected data structure:

```
/path/to/data/
├── MME/
│   └── MME_Benchmark_release_version/
├── MMBench/
├── ScienceQA/
├── TextVQA/
├── POPE/
├── VQAv2/
├── GQA/
└── coco/
    ├── train2014/
    └── refcoco/
```

## Supported Models

| Model                  | Evaluation Script                | Grid Type | Parameter Type |
| ---------------------- | -------------------------------- | --------- | -------------- |
| LLaVA-1.5-7B           | `scripts/llava/eval_llava.sh`    | Fixed     | Absolute       |
| LLaVA-NeXT-7B          | `scripts/llava/eval_llava.sh`    | Fixed     | Absolute       |
| Qwen2.5-VL-7B-Instruct | `scripts/qwen/eval_qwen.sh`      | Dynamic   | Ratio          |
| Qwen3-VL-8B-Instruct   | `scripts/qwen/eval_qwen.sh`      | Dynamic   | Ratio          |
| InternVL3.5-8B         | `scripts/internvl3_5/eval_internvl.sh` | Dynamic   | Ratio          |

## Implementation Details

### Stage 1: VE-Stage Token Selection

**Location:** `llava/model/spatial_anchor.py` (LLaVA), `qwen/model/spatial_anchor_qwen.py` (Qwen)

**Part 1: Salient Region Anchoring**

Algorithm:
1. Partition the image patch grid into M non-overlapping regions
2. Compute region-level saliency from shallow VE layer CLS-attention weights
3. Allocate token budget to each region proportional to its saliency, with minimum one token per region
4. Within each region, select top-k tokens based on their individual attention weights
5. Form the anchor set by combining tokens from all regions

**Part 2: Diverse Evidence Complementation**

Algorithm:
1. Use deep VE layer attention weights and L2-normalized feature vectors
2. For each unselected token, compute novelty score as 1 minus maximum cosine similarity to anchor set
3. Combine novelty score with deep-layer attention to obtain complementary score
4. Select top-K2 tokens with highest complementary scores
5. Merge with anchor set to form final candidate set

**Key features:**
- Region-based allocation ensures spatial coverage across the entire image
- Two-layer selection captures both local saliency and global complementary evidence
- Novelty scoring reduces feature redundancy
- No token merging, maintains original token granularity

### Stage 2: LLM-Stage Pseudo-Label Pruning

**Location:** `llava/model/language_model/llava_llama_x.py` (LLaVA), `qwen/model/qwen2_5_vl_custom.py` (Qwen)

**Algorithm:**
1. At pruning layer L, recompute value vectors from layer L-1 hidden states
2. Pass layer L outputs through final LayerNorm and LM head to generate pseudo-labels
3. For each visual token, decompose its contribution to pseudo-label logits using attention weights
4. Compute saliency scores by summing ReLU-gated contributions across prediction positions
5. Select top-K tokens based on saliency rankings

**Key features:**
- Layer-local pseudo-labels capture what the model would predict at intermediate layers
- Logit decomposition attributes importance to individual visual tokens
- Ranking-based selection prioritizes tokens with highest contribution to predictions
- Pure forward pass, no gradients required

## Direct Python Invocation

For advanced use cases, you can directly invoke the evaluation modules:

**LLaVA:**
```bash
python -m llava.eval.model_vqa_loader \
    --model-path /path/to/llava-v1.5-7b \
    --question-file /path/to/data/MME/llava_mme.jsonl \
    --image-folder /path/to/data/MME/MME_Benchmark_release_version \
    --answers-file ./results/llava15_mme_answers.jsonl \
    --temperature 0 \
    --visual_token_num 96 \
    --use_spatial_anchor \
    --locality_radius 17.8 \
    --layer_list '[15]' \
    --image_token_list '[36]' \
    --conv-mode vicuna_v1
```

**Qwen:**
```bash
python -m qwen.eval.model_vqa_loader \
    --model-path /path/to/Qwen2.5-VL-7B-Instruct \
    --question-file /path/to/data/MME/llava_mme.jsonl \
    --image-folder /path/to/data/MME/MME_Benchmark_release_version \
    --answers-file ./results/qwen25_mme_answers.jsonl \
    --temperature 0 \
    --image-token-ratio 0.168 \
    --use_spatial_anchor \
    --locality_radius_ratio 0.8 \
    --layer-list '[15]' \
    --image-token-ratio-list '[0.271]'
```
