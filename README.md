# Text-to-Image Generation with LoRA Fine-Tuning

Fine-tuning **Stable Diffusion v1.5** with **LoRA** to generate flower images from text, and fixing a real failure: the model misread flower names such as *"Bishop of Llandaff"* (drew a bird) and *"colt's foot"* (drew feet).

> Deep Learning Final Project, Alexandria National University (2026–2027)

![Test samples across all models](results/test_samples_all.jpg)

---

## Highlights

- Three LoRA experiments on a free Kaggle T4 GPU, each about 45 minutes of training
- Found that the base model misreads rare flower names, traced the cause to the **text encoder**, and fixed it by training LoRA on the **text encoder + U-Net** with a custom training loop
- Best model improved **FID from 163.2 to 141.4** on held-out captions
- Trains only **0.4%** of the U-Net and **1%** of the text encoder parameters

---

## Dataset

[Oxford 102 Flowers with BLIP captions](https://huggingface.co/datasets/pranked03/flowers-blip-captions): 6,552 images of 102 flower species. Each image has a text caption, for example *"a close up of a passion flower"*.

**Preprocessing**

- Removed images with missing or very short captions (none were removed)
- Center-cropped and resized to 512×512
- Normalized pixels to [-1, 1]; random horizontal flip during training
- Held out **50 images** (never used in training) for evaluation

![Dataset samples](results/dataset_samples.png)

---

## Model

**Stable Diffusion v1.5** generates images in four parts:

| Component | Role |
|---|---|
| **CLIP Text Encoder** (Transformer) | Turns the prompt into embeddings |
| **U-Net** with cross-attention | Removes noise step by step, guided by the text through cross-attention |
| **VAE** | Converts between images and the latent space |
| **Scheduler** | Controls the denoising steps |

**LoRA** (Low-Rank Adaptation) freezes the original weights and adds small trainable matrices to the attention layers, so the model can be adapted cheaply.

---

## Experiments

| | Exp 1 | Exp 2 | Exp 3 |
|---|---|---|---|
| LoRA on | U-Net | U-Net | **U-Net + Text Encoder** |
| Rank | 4 | 16 | 16 |
| Training images | 1,000 | 6,502 | 6,502 |
| Steps | 500 | 1,500 | 1,500 |
| Precision | fp32 | fp16 | fp16 |
| Training time (T4) | 53 min | 43 min | 43 min |
| Script | diffusers official | diffusers official | custom loop ([`scripts/train_lora_te.py`](scripts/train_lora_te.py)) |

Shared settings: batch size 2 × gradient accumulation 2, AdamW, cosine schedule, learning rate 1e-4 (5e-5 for the text encoder in Exp 3), seed 42.

![Training loss](results/loss_comparison_all.png)

The loss drops quickly and then levels off near 0.15 in all runs. In diffusion training, the loss mostly depends on the random noise level of each step, so it is not a good way to compare models. The curves of Exp 1 and Exp 2 match closely because both used the same seed.

---

## Results

Evaluated on **50 held-out captions**, same seeds for every model:

| Model | CLIP Score ↑ | FID ↓ |
|---|---|---|
| Base SD v1.5 | 31.87 | 163.2 |
| LoRA v1 (rank 4, 1k images) | **32.37** | 171.3 |
| LoRA v2 (rank 16, full data) | 32.29 | 154.2 |
| **LoRA v3 (U-Net + Text Encoder)** | 31.87 | **141.4** |

- **FID:** LoRA v3 produces images closest to real flower photos (−22 vs. base).
- **CLIP Score** barely changes. CLIP itself shares the same misreading (it also links "bishop" to a bird), so it does not reward the corrected images. All differences are within about 0.5 points.
- With only 50 samples, FID is noisy; treat the numbers as indicators, not final proof.

---

## The failure and the fix

With the original captions, the base model and the U-Net-only LoRAs read flower names literally:

| Caption | Base / LoRA v1 / LoRA v2 | LoRA v3 (+ Text Encoder) |
|---|---|---|
| *a red bishop of llandaff …* | a red **bird** (Red Bishop) | red flowers ✅ |
| *two yellow colt's foots …* | yellow shoes, then human **feet** | no feet; yellow shapes in grass (partial) |
| *a yellow iris …* | generic yellow flower | iris shape with drooping petals ✅ |

**Why:** the meaning of a word lives in the CLIP text encoder. LoRA on the U-Net alone, even with 6× more data and a 4× larger rank, could not change it. Training LoRA on the text encoder too fixed most cases.

**Prompt engineering confirms the cause.** Rewriting the prompt (*"coltsfoot flowers (Tussilago farfara)"*, *"Bishop of Llandaff dahlia"*) with a negative prompt (*"feet, legs, bird"*) also produced flowers:

![Prompt fix](results/prompt_fix.jpg)

---

## Challenges solved

| Problem | Cause | Fix |
|---|---|---|
| `ImportError: torchao` | Old `torchao` version on Kaggle not supported by `peft` | Uninstalled `torchao` (not needed) |
| `Attempting to unscale FP16 gradients` | LoRA weights are upcast to fp32 only when `--mixed_precision=fp16` is passed to the script itself, not just to `accelerate` | Passed the flag to both; training became **3.6× faster** (6.36 → 1.75 s/step) |
| Black images | Safety checker false positives on flowers | Regenerated flagged images with a new seed (4 of 50) |
| `CLIPScore` crash | `torchmetrics` not compatible with the new `transformers` output | Computed CLIP score directly with `CLIPModel` |
| Browser crash | 100 progress bars in one cell | Disabled the pipeline progress bar |

---

## Usage

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
pipe.load_lora_weights("weights", weight_name="lora_v3.safetensors")

image = pipe("a red bishop of llandaff in the garden").images[0]
image.save("flower.png")
```

---

## Repository structure

```
├── text-to-image.ipynb     # full notebook: data, training, evaluation
├── scripts/
│   └── train_lora_te.py    # custom LoRA training (U-Net + text encoder)
├── weights/
│   ├── lora_v1.safetensors
│   ├── lora_v2.safetensors
│   └── lora_v3.safetensors # best model
└── results/                # plots, sample images, metrics.csv
```

---

## Limitations and future work

- *Colt's foot* is only partly fixed; longer training or textual inversion could teach the exact flower shape.
- Evaluation used 50 images because of GPU limits; a larger set would make FID more reliable.
- Try a newer base model (for example SDXL) with more GPU memory.

## Tools

PyTorch · Hugging Face Diffusers · Transformers · PEFT · torchmetrics · Kaggle (NVIDIA T4)
