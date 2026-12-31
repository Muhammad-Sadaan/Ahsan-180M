# Model Card — Ahsan-180M

## Model summary

- **Name:** Ahsan-180M
- **Type:** Decoder-only causal language model (Llama-style with GQA, RoPE, SwiGLU, RMSNorm, QK-norm, tied embeddings)
- **Parameters:** 179,678,720 (~179.7M): ~128.2M transformer core + ~51.5M shared input/output embeddings
- **Tokenizer:** GPT-2 BPE, 50,257 vocab via `tiktoken` (EOT id 50,256)
- **Context length:** 1024 tokens
- **Languages:** English
- **Status:** Base-model pretraining in progress (session 1: 530.05M / 2.0B tokens). Instruction-tuned release is planned.
- **Hardware:** 2× NVIDIA Tesla T4 (14.6 GB each), free Kaggle notebooks

## Training data

Streamed from Hugging Face with a token-weighted fair queue:

| Dataset | Config | Field | Share |
|---|---|---|---:|
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `text` | 62% |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `text` | 18% |
| `wikimedia/wikipedia` | `20231101.en` | `text` | 5% |
| `codeparrot/codeparrot-clean` | default | `content` | 10% |
| `HuggingFaceTB/finemath` | `finemath-4plus` | `text` | 5% |

Documents are truncated to 100k chars and separated by EOT tokens. The first 200 documents per source are held out for fixed validation. Each upstream dataset has its own license/terms; consult its card before reuse or redistribution.

## Training procedure

- 30,518 optimizer steps target × 65,536 tokens/step = 2.0B tokens
- AdamW, lr 6e-4, β (0.9, 0.95), weight decay 0.1, grad clip 1.0, warmup 500, cosine decay to 10%
- FP16 autocast + GradScaler, `nn.DataParallel` across 2×T4, effective global batch 8 sequences × 8 grad-accum × 1024 tokens
- Time-budgeted sessions (690 min), checkpoints every 500 steps, model snapshots every 5000 steps
- Pretraining compute target: ≈2.16×10¹⁸ FLOPs

## Evaluation

Session 1 validation curve (fixed 32,769-token validation set built from held-out source documents):

| Step | Val loss | Val ppl |
|---:|---:|---:|
| 500 | 4.6564 | 105.3 |
| 1000 | 3.4568 | 31.7 |
| 2000 | 2.8377 | 17.1 |
| 3000 | 2.6343 | 13.9 |
| 4000 | 2.4426 | 11.5 |
| 5000 | 2.3398 | 10.4 |
| 6000 | 2.3283 | 10.3 |
| 7000 | 2.3080 | 10.1 |
| 8000 | 2.2336 | 9.3 |

No broad zero-shot benchmark claims are made yet. Standard small-model benchmarks (e.g. LAMBADA, PIQA, ARC-Easy, HellaSwag, BLiMP) and instruction-following evals are planned after pretraining/SFT.

## Intended uses

- Education and reproducible research on free-tier GPU training
- Baseline for small-model pretraining/SFT/RL experiments
- Study of intermediate checkpoints and data-mixture effects
- Not intended for production, factual QA, high-stakes decisions, or tasks requiring long context/reasoning.

## Limitations

- Undertrained relative to modern 135M–270M models trained on trillions of tokens
- 1024-token context
- Weak reasoning, math, factual knowledge, and multi-turn coherence expected at this budget
- Base model is not instruction-following until SFT is completed
- Data revision pinning is needed for exact reproducibility; upstream licenses must be audited before release

## License

Code/weights: Apache-2.0. Upstream dataset licenses/terms apply separately.
