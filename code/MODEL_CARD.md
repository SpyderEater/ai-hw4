---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language: [uk]
license: gemma
tags: [lora, unsloth, math, program-of-thought, distillation]
---
# mamaylm-4b-ukr-math-pot-lora

LoRA adapter for **INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0** that solves Ukrainian grade-5 math word problems with **Program-of-Thought**: the model writes a one–two sentence plan and a Python program; the program is executed and its `answer` variable (int / `Fraction` / `Decimal`) is formatted as the answer (`1220`, `17.7`, `9/10`).

Homework 4, AI 2026 (Kaggle: Ukrainian school math SLM).

## Training data
- **Problems:** `train.csv` of the competition (Kmit Math 5, CC BY 4.0) minus a stratified 20% validation split (306 problems, seed 42). Up to 32 problems per skill were used — **884 problems**.
- **Solutions (distillation):** written by the open model `Qwen3-4B-Instruct-2507` (via `unsloth/Qwen3-4B-Instruct-2507`) with a zero-shot Program-of-Thought prompt, greedy; problems it failed got a second sampled pass (T=0.7) with the dataset's hints in the prompt. A solution was kept **only if its executed program returned the reference answer**: **854 examples** (96.6%). The training prompt never contains hints.
- No proprietary models, no validation or test data.

## Training setup
Unsloth, LoRA r=16, alpha=32, dropout 0, all attention and MLP projections of the language model (vision tower frozen), 29.8M trainable parameters. 1 epoch, lr 2e-4, cosine schedule, 5% warmup, AdamW 8-bit, weight decay 0.01, batch 1 × gradient accumulation 8, max length 512, loss on responses only. Hardware: Colab T4 (Unsloth runs Gemma 3 in float32 there).

## Evaluation (validation split, 306 problems)
| setup | accuracy |
|---|---|
| best prompting baseline: Gemma-3-4B-it, few-shot Program-of-Thought | 0.912 |
| MamayLM-4B (base), few-shot Program-of-Thought | 0.899 |
| **this adapter**, zero-shot prompt, greedy + resample if the code fails | **0.964** |
| this adapter + self-consistency (k=5 + greedy, majority vote) on the 4 weakest skills | 0.967 |

Kaggle public leaderboard: 0.978 (greedy), 0.981 (with self-consistency).

Known weaknesses: rounding to thousands (sometimes returns the number of thousands instead of the rounded number) and integer division by 10/100/1000, where the dataset expects a common fraction but the model writes a decimal.

## Usage
The prompt (`POT_RULES`), code extraction and the sandboxed executor are in the homework repository (`notebooks/01_main_pipeline.ipynb`).

```python
from unsloth import FastModel
model, proc = FastModel.from_pretrained("НІК/mamaylm-4b-ukr-math-pot-lora", max_seq_length=1024)
FastModel.for_inference(model)
```
