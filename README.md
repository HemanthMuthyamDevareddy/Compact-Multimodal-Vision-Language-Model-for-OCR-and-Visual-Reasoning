<p align="center">
  <h1 align="center">🔬 Compact Multimodal Vision-Language Model for OCR and Visual Reasoning</h1>
  <p align="center">
    <em>High-resolution multimodal reasoning on a 6 GB consumer GPU</em>
  </p>
  <p align="center">
    <a href="#benchmark-results"><img alt="ScienceQA" src="https://img.shields.io/badge/ScienceQA-55.73%25-brightgreen?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Format Compliance" src="https://img.shields.io/badge/Format_Compliance-99.95%25-blue?style=flat-square"/></a>
    <a href="#benchmark-results"><img alt="Loop Rate" src="https://img.shields.io/badge/Loop_Rate-0.05%25-green?style=flat-square"/></a>
    <a href="https://huggingface.co/Hemanth2421/grounded-vlm-0.5b"><img alt="Hugging Face Weights" src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hemanth2421%2Fgrounded--vlm--0.5b-yellow?style=flat-square"/></a>
  </p>
</p>

---

An end-to-end **Vision-Language Model** built from scratch in PyTorch, designed around two core goals:

1. **Fit entirely within 6–16 GB of VRAM** — trained and evaluated on a single RTX 4050 Laptop 6 GB or Kaggle T4 × 2.
2. **Genuinely look at the image** — visual grounding regularization and a novel gradient-free weight-editing stage ensure the model follows structured reasoning rules without degenerate repetition.

The result: a sub-billion-parameter model (Qwen2.5-0.5B + InternViT-300M) that reaches **55.73 %** on ScienceQA multimodal, maintains **99.95 %** output format compliance, and keeps repetition loops down to **0.05 %**.

---

## Table of Contents

- [Architecture](#architecture)
- [Training Pipeline](#training-pipeline)
  - [Stage 1 — Bridge Alignment](#stage-1--bridge-alignment)
  - [Stage 2 — Instruction Tuning](#stage-2--instruction-tuning)
  - [Stage 3 — OCR & Document SFT](#stage-3--ocr--document-sft)
  - [Stage 4 — Gradient-Free SVD Subspace Polish](#stage-4--gradient-free-svd-subspace-polish-weight-edits-without-training)
- [Key Engineering Contributions](#key-engineering-contributions)
- [Benchmark Results](#benchmark-results)
- [Multi-Tile OCR Ablation](#multi-tile-ocr-ablation)
- [Quickstart](#quickstart)
- [Pretrained Weights](#pretrained-weights)
- [Repository Structure](#repository-structure)
- [License](#license)

---

## Architecture

```mermaid
%%{init: {'theme': 'base', 'flowchart': {'nodeSpacing': 30, 'rankSpacing': 32, 'padding': 16}, 'themeVariables': {'fontSize': '18px', 'primaryColor': '#f8fafc', 'primaryTextColor': '#0f172a', 'primaryBorderColor': '#475569', 'lineColor': '#475569'}}}%%
flowchart LR
    V["Vision Encoder\n448×448 Tiling\nInternViT-300M (22L)"]
    U["Pixel Unshuffle\n2×2 Compress (4.2M)\n1024 → 256 tok/tile"]
    R["Visual Reasoner\n2D-RoPE · Window Attn\nZero-Deadlock (30.4M)"]
    P["SwiGLU Projector\nSkip + L2 Sphere Norm\nr = 0.50 (13.0M)"]
    L["Qwen2.5-0.5B + Stage 4\nbf16 · Hidden CE Slice\nSVD Polish (No Train)"]

    V --> U --> R --> P --> L

    style V fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0f172a
    style U fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    style R fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
    style P fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#0f172a
    style L fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
```

| Component | Parameters | Details |
|:--|--:|:--|
| **InternViT-300M-448px** | ~300 M | Frozen encoder, truncated to 22/24 layers. Chunked forward (`vit_chunk_size=3`) bounds activation memory across tiles. |
| **Pixel Unshuffle** | 4.20 M | 2×2 spatial grouping → linear `4·D_vit → D_vit` projection. Compresses 1,024 patches to 256 tokens per tile. |
| **Visual Reasoner** | 30.41 M | 2-layer transformer with 2D Rotary Position Embeddings on (Q, K), GQA (16 heads / 4 KV heads), windowed attention across neighbor tiles + global macro view. Zero-deadlock initialization. |
| **SwiGLU Projector** | 12.98 M | Gated MLP (`hidden_mult=4`) with linear skip (`σ = 0.01`) and fixed L2 sphere normalization (`norm_scale=0.50`) matching `Qwen2.5` `embed_tokens` radius. |
| **Qwen2.5-0.5B** | ~494 M | Dense `bf16` backbone. LoRA (`r=32`, `α=64`) on all 7 linear modules during Stages 2–3 (**17.60 M** trainable). |

**Trainable parameter budget by stage:** Stage 1 ≈ **47.59 M** (bridge only) → Stages 2–3 ≈ **65.18 M** (bridge + LoRA) → Stage 4: **0** (gradient-free weight editing).

---

## Training Pipeline

This project uses a **4-stage training pipeline**. The first three stages are standard supervised fine-tuning; the fourth is a gradient-free weight-editing procedure that is a key contribution of this work.

### Stage 1 — Bridge Alignment

> **Goal:** Teach the projector and visual reasoner to map ViT features into the LLM embedding space.

| | |
|:--|:--|
| **Trainable** | Projector + Visual Reasoner (LLM & ViT frozen) |
| **Data** | 15 K VQAv2 samples from [The Cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) |
| **LR** | 2 × 10⁻⁴, cosine decay to 0 |
| **Key losses** | Standard CE + decaying SigLIP alignment (0.15 → 0.0) + cross-image decorrelation + spatial patch diversity |

The grounding losses prevent the common failure mode where the bridge module collapses to a constant vector and the LLM learns to ignore visual tokens entirely.

### Stage 2 — Instruction Tuning

> **Goal:** Teach the model to follow conversational multimodal instructions.

| | |
|:--|:--|
| **Trainable** | Projector + Visual Reasoner + LLM LoRA (r=32, α=64) |
| **Data** | 18 K A-OKVQA samples (Qwen ChatML format) |
| **LR** | Dual param groups: LoRA 3 × 10⁻⁵, bridge 1.5 × 10⁻⁴ (conservative LoRA LR prevents early-layer attention collapse) |
| **Resumes from** | Stage 1 checkpoint |

### Stage 3 — OCR & Document SFT

> **Goal:** Specialize the model for high-resolution document understanding.

| | |
|:--|:--|
| **Trainable** | Same as Stage 2 (optionally unfreezes last 6 ViT layers at LR 1 × 10⁻⁶ if metrics plateau) |
| **Data** | 22 K curated samples: DocVQA (5K), ChartQA (5K), TextVQA (5K), InfoVQA (3K), Pixmo Charts (2K), Pixmo Tables (2K) |
| **LR** | LoRA 1 × 10⁻⁵, bridge 5 × 10⁻⁵ |
| **Early stopping** | Monitors held-out ANLS on DocVQA/ChartQA val (patience = 3) |

### Stage 4 — Gradient-Free SVD Subspace Polish *(Weight Edits Without Training)*

**Key innovation: weight editing as a first-class pipeline stage.** After Stages 1–3, standard gradient descent left the model with a grounding-vs-fluency trade-off: instruction tuning improved VQA formatting, yet bridge drift and uncalibrated LoRA updates caused two severe decoding failures — **output looping (~30 %)** and **rule-breaking outputs (~40 % compliance)** missing the required `Final Answer:` tag.

Instead of running costly extra RL or SFT epochs, **Stage 4 directly edits the trained weights in SVD subspace with zero gradient updates** (`scripts/svd_subspace_polish.py`) to restore rule-following and eliminate repetition loops.

**Three-step weight-editing procedure:**

1. **Cross-stage bridge interpolation** — Re-anchor the Stage-2/3 bridge (`pixel_unshuffle`, `visual_reasoner`, `projector`) toward the visually grounded Stage-1 checkpoint:
   $$W_{\text{mix}} = (1 - \alpha) \cdot W_{\text{stage2}} + \alpha \cdot W_{\text{stage1}}, \quad \alpha = 0.50$$

2. **SVD subspace tail denoising** — Decompose the learned bridge weight delta relative to the initial checkpoint via SVD, preserve the top-$k$ high-energy singular directions (core task signal), and attenuate the noisy high-rank tail:
   $$\Delta = W_{\text{mix}} - W_{\text{base}} = U S V^\top, \qquad W_{\text{polished}} = W_{\text{base}} + U_{:k} S_{:k} V_{:k}^\top + \tau \cdot \left(\Delta - U_{:k} S_{:k} V_{:k}^\top\right)$$
   with $k = 16$ preserved directions and tail damping $\tau = 0.70$.

3. **Depth-aware LoRA weight scaling** — Independently rescales `lora_B` adapter matrices across transformer depth bands (`c_early` for layers 0–7, `c_mid` for layers 8–15, `c_deep` for layers 16–23) to prevent early-layer visual attention hijacking while preserving deep-layer rule formatting (`Final Answer:` compliance). Coupled with clean greedy decoding (`no_repeat_ngram_size=0`, `repetition_penalty=1.0`), this stops the model from either repeating itself or dodging structured answer tags.

**Measured impact of Stage 4 (zero extra training steps):**

| Metric | Before Weight Edits | After Stage 4 Weight Edits |
|:--|:--:|:--:|
| Degenerate loop rate | ~30 % | **0.05 %** |
| Rule / format compliance (`Final Answer:`) | ~40 % | **99.95 %** |
| ScienceQA full test accuracy | — | **55.73 %** |

**Note:** During Stages 1–3, `SubspaceDirectionTracker` (`model/grounding_losses.py`) periodically snapshots parameter delta norms, step cosines, and top-16 `(U, S, Vₕ)` decompositions every 500 steps. Stage 4 uses this trajectory record to separate coherent feature-alignment directions from optimization noise.

---

## Key Engineering Contributions

### 1. Zero-Deadlock Initialization

Standard practice zero-initializes both the LayerScale scalar (`γ = 0`) and the output projection (`W_down = 0`) so each block starts as an identity function. However, this creates a gradient deadlock:

$$\frac{\partial \mathcal{L}}{\partial \gamma} = 0 \quad \text{and} \quad \frac{\partial \mathcal{L}}{\partial W} = 0 \quad \text{simultaneously}$$

Neither parameter can begin learning. Our fix: zero-init `o_proj` and `w_down` but set `γ = 0.1` (non-zero), guaranteeing identity pass-through at step 0 while allowing immediate gradient flow through the LayerScale path.

### 2. L2 Sphere Projection

Instead of relying on LayerNorm to stabilize the vision→language bridge (which still allows radial explosion during training), the projector normalizes all visual tokens onto a fixed-radius L2 sphere:

$$Y = \frac{\text{SwiGLU}(X) + \text{Skip}(X)}{||\text{SwiGLU}(X) + \text{Skip}(X)||_2} \cdot r, \quad r = 0.50$$

The radius $r$ is set to match the empirical norm of `Qwen2.5` `embed_tokens` outputs, ensuring visual tokens enter the LLM at the same scale as text tokens.

### 3. Hidden-State CE Slicing

Standard VLM training computes `lm_head(hidden_states)` over the full sequence, materializing a `[B, S, V]` float32 logit tensor (where $V = 151{,}936$ for `Qwen2.5`).

Instead, `compute_ce_from_hidden()` slices only the valid target positions (`label != -100`) from `hidden_states` *before* projecting through `lm_head`, shrinking the logit tensor from `[B, S, V]` to `[N_valid, V]` and saving ~1.8 GB of activation VRAM per forward pass with exact gradient equivalence.

### 4. Method-B Grounding Losses

A suite of regularization losses applied during Stage 1 to prevent the vision-language bridge from collapsing:

| Loss | Purpose |
|:--|:--|
| **Cross-Image Decorrelation** | FIFO memory bank of pooled visual embeddings. Penalizes squared cosine similarity to prevent all images from mapping to the same vector (`cos(red, blue)` lowered `0.878 → 0.095`). |
| **Spatial Patch Diversity** | Off-diagonal Gram matrix penalty. Prevents within-image token collapse. |
| **Decaying SigLIP** | Attention-pooled visual→text alignment with learnable temperature. Cosine-decays from 0.15 → 0.0 to bootstrap alignment without overfitting to retrieval. |

### 5. Chunked ViT Encoding

For high-tile-count images (up to 12 tiles), encoding all tiles through InternViT simultaneously can spike activation memory past a 6 GB GPU budget. `VLM` slices the tile batch into groups of `vit_chunk_size=3` and concatenates outputs cleanly to stay comfortably within consumer GPU memory limits.

---

## Benchmark Results

Evaluated on full official test splits from the standalone merged checkpoint (`scripts/merge_lora.py`):

| Benchmark | Split | Metric | Score | Notes |
|:--|:--|:--|:--:|:--|
| **ScienceQA** | Full test (2,017 images) | Accuracy | **55.73 %** | `1,124 / 2,017` — Social: 62.6 %, Language: 52.3 %, Natural: 51.5 % |
| **OCRBench** | Full test (1,000 images, `max_tiles=8`) | NLS / Acc | **0.1395** / 1.00 % | DocVQA NLS 0.1909, SceneText NLS 0.1651 (`92.9%` fmt) |
| **ScienceQA** | Decoding reliability | Format / Loops | **99.95 % / 0.05 %** | Restored via Stage 4 weight edits + clean greedy decoding |

**Note:** OCR performance is bounded by the 0.5B LLM backbone — the model can localize text in images (high NLS on sub-word overlap) but lacks the vocabulary and decoding capacity for precise character-level transcription. Scaling to Qwen2.5-1.5B with the same architecture is expected to significantly improve OCR metrics while remaining within the 16 GB VRAM envelope.

---

## Multi-Tile OCR Ablation

Measured on a stratified 100-sample OCRBench golden set + 100-sample TextVQA/ChartQA validation sets:

| Max Tiles | OCRBench NLS | TextVQA Acc | ChartQA Acc | Inference Time |
|:--:|:--:|:--:|:--:|:--:|
| 2 | 0.1128 | 8.33 % | 6.0 % | 268 s |
| 4 | 0.1119 | 8.33 % | 6.0 % | 352 s |
| 8 | 0.1136 | 8.33 % | 4.0 % | 463 s |
| 12 | 0.1166 | 9.00 % | 4.0 % | 896 s |

**Key finding:** Additional tiles provide marginal returns (NLS plateau ~0.11–0.12) because the 0.5B LLM backbone — not visual resolution — is the accuracy bottleneck. Doc-oriented VQA NLS does improve modestly (0.22 → 0.24) with more tiles, confirming the vision pipeline captures finer spatial detail even when the decoder cannot fully exploit it.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/HemanthMuthyamDevareddy/Compact-Multimodal-Vision-Language-Model-for-OCR-and-Visual-Reasoning.git
cd Compact-Multimodal-Vision-Language-Model-for-OCR-and-Visual-Reasoning
pip install -r requirements.txt
```

### 2. Run Verification Tests

```bash
# Tensor shapes, 2D-RoPE invariance (ε < 5e-6), zero-init contracts
python scripts/sanity_check_shapes.py

# Windowed attention mask correctness (6/6 tests)
python scripts/test_attention_mask.py

# <image> placeholder splicing & position ID continuation (7/7 tests)
python scripts/test_image_splicing.py

# Fast GPU/CPU forward+backward smoke test (3 steps)
python train.py --config configs/stage1_align.yaml --smoke-test
```

### 3. Train (Full Pipeline)

```bash
# Stage 1: Bridge-only grounding alignment (LLM frozen)
python train.py --config configs/stage1_align.yaml

# Stage 2: Multimodal instruction tuning (LoRA + bridge)
python train.py --config configs/stage2_instruct.yaml

# Stage 3: OCR & Document SFT
python train.py --config configs/stage3_ocr_sft.yaml
```

### 4. Apply Gradient-Free Polish & Merge

```bash
# Stage 4: SVD subspace polish (gradient-free; optional: --c-early / --c-mid / --c-deep)
python scripts/svd_subspace_polish.py \
  --base-bridge checkpoints/stage1/checkpoint-step500 \
  --stage1-dir checkpoints/stage1/final \
  --stage2-dir checkpoints/stage2/final \
  --out-dir checkpoints/polished/final \
  --alpha-bridge 0.50 --top-k-bridge 16 --tail-bridge 0.70

# Merge LoRA into standalone checkpoint
python scripts/merge_lora.py \
  --checkpoint checkpoints/polished/final --precision fp16
```

### 5. Evaluate

```bash
# ScienceQA (full test)
python eval_benchmarks.py \
  --checkpoint checkpoints/polished/final \
  --dataset science_qa --limit -1

# OCRBench (1,000 images, 10 categories)
python eval_ocrbench.py \
  --checkpoint checkpoints/polished/final \
  --max-tiles 8 --chunk-size 4 --greedy

# Multi-tile OCR sweep (stratified OCRBench + optional golden TextVQA/ChartQA cache)
python scripts/eval_ocr_tiles.py \
  --checkpoint checkpoints/polished/final \
  --tiles 2 4 8 12 --chunk-size 3
```

---

## Pretrained Weights

The final **Stage-4 SVD-polished standalone checkpoint** (`edited_llm/` + `training_state.pt`) is hosted on Hugging Face:

- **Model Weights:** [huggingface.co/Hemanth2421/grounded-vlm-0.5b](https://huggingface.co/Hemanth2421/grounded-vlm-0.5b)

```python
from PIL import Image
from huggingface_hub import snapshot_download
from model.vlm import VLM

ckpt_dir = snapshot_download("Hemanth2421/grounded-vlm-0.5b")
model = VLM.from_checkpoint("configs/model.yaml", ckpt_dir, device="cuda:0")
model.eval()

img = Image.open("sample.jpg").convert("RGB")
prompt = (
    "<|im_start|>user\n<image>\nQuestion: What is shown in this image?\n\n"
    "Instruction: Provide concise step-by-step visual reasoning and state your final answer "
    "at the very end in the exact format 'Final Answer: [Answer]'.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
print(model.generate(img, prompt, max_new_tokens=128, do_sample=False))
```

---

## Repository Structure

```
vlm-project/
├── configs/
│   ├── model.yaml                  # Backbone, 2D-RoPE, projector, LoRA & bf16 settings
│   ├── stage1_align.yaml           # Stage 1: bridge alignment (SigLIP + Grounding)
│   ├── stage2_instruct.yaml        # Stage 2: instruction tuning (dual-LR LoRA)
│   └── stage3_ocr_sft.yaml         # Stage 3: OCR/DocVQA specialization
│
├── model/
│   ├── vlm.py                      # Main VLM orchestrator (chunked ViT, hidden-sliced CE)
│   ├── vision_encoder.py           # Truncated InternViT-300M-448px wrapper
│   ├── pixel_unshuffle.py          # 2×2 spatial compressor (1024 → 256 tokens/tile)
│   ├── visual_reasoner.py          # 2-layer 2D-RoPE windowed attention (zero-deadlock init)
│   ├── projector.py                # Skip-SwiGLU projector with L2 sphere normalization
│   ├── grounding_losses.py         # Decorrelation, spatial diversity, SigLIP, SVD tracker
│   ├── attention_mask.py           # Windowed neighbor + macro attention masks
│   ├── rope_2d.py                  # 2D Rotary Position Embeddings
│   ├── tiling.py                   # Dynamic aspect-ratio tiling
│   ├── qlora_utils.py              # Dense bf16/fp16 & optional 4-bit QLoRA loader
│   └── __init__.py                 # Runtime patches for InternViT compatibility
│
├── data/
│   ├── datasets.py                 # Qwen ChatML formatting, prompt masking, tile collation
│   └── preprocessing/
│       └── build_shards.py         # WebDataset shard builder with dedup & filtering
│
├── scripts/
│   ├── svd_subspace_polish.py      # 🔑 Stage 4: gradient-free weight editing CLI
│   ├── merge_lora.py               # LoRA adapter merge & verification
│   ├── eval_ocr_tiles.py           # Multi-tile golden-set evaluator
│   ├── sanity_check_shapes.py      # Shape, RoPE invariance, zero-init contract tests
│   ├── test_attention_mask.py      # Windowed attention mask unit tests
│   ├── test_image_splicing.py      # <image> splicing & position ID tests
│   ├── overfit_single_batch.py     # Single-example convergence check
│   ├── plot_metrics.py             # Training metrics visualization
│   └── setup_sample_datasets.py    # Download & prepare sample datasets
│
├── train.py                        # Accelerate/DeepSpeed training with grounding & SVD tracking
├── eval_benchmarks.py              # Unified evaluator (ScienceQA, AI2D, TextVQA, ChartQA)
├── eval_ocrbench.py                # Full OCRBench (1,000 images, 10 categories)
├── requirements.txt                # Project dependencies
├── deepspeed_config.json           # ZeRO-2 config (Linux)
├── run_pipeline.sh                 # Full training pipeline runner (Linux)
├── run_pipeline.bat                # Full training pipeline runner (Windows)
└── LICENSE                         # Apache 2.0 License
```

---

## License

This project is released for research and educational purposes. The pretrained model weights are subject to their respective licenses:
- **InternViT-300M-448px**: [MIT License](https://huggingface.co/OpenGVLab/InternViT-300M-448px)
- **Qwen2.5-0.5B**: [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B)
