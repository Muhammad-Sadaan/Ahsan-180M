# Ahsan-180M

**An open, reproducible ~180M-parameter English language model trained from scratch on free Kaggle 2×T4 GPUs.**

> **Status: pretraining in progress.** Sessions 1 and 2 are complete (**15,581 / 30,518 steps**, **1.021B / 2.0B tokens — 51.1%**). Session 3 (`ahsan-180m-resume-2`) is currently continuing from step 15581. Instruction tuning is planned next. See [Current status](#current-status).

---

## Why this project exists

Most open small language models (SmolLM2-135M, Gemma-3-270M, Qwen2.5-0.5B, Pythia, OLMo, …) publish weights and papers, but their training budgets require clusters and weeks of compute. Fully reproducible educational pipelines (TinyStories, nanoGPT) are usually smaller, narrow, or base-only.

**Ahsan fills a specific gap:** a complete, end-to-end recipe at ~180M scale — data streaming → tokenizer → pretraining → instruction tuning → evaluation → logs — that a student or independent developer can actually reproduce and modify with **free Kaggle GPU hours (2× Tesla T4)**.

The goal is **not** to beat Gemma or SmolLM on leaderboards. The goal is to make the thing that was hard to find: an open, free-tier-reproducible small language model with a full pipeline and honest compute accounting.

---

## Model architecture

| Property | Value |
|---|---:|
| Parameter count | **179,678,720** (~179.7M) |
| Transformer core params | ~128.2M |
| Embedding params (tied) | ~51.5M |
| Layers | 12 |
| Model dimension | 1024 |
| Attention | 16 query heads / 4 KV heads (GQA), head dim 64, QK-norm |
| MLP | SwiGLU, hidden dim 2624 |
| Normalization | RMSNorm |
| Position encoding | RoPE (θ = 10,000) |
| Context length | 1024 tokens |
| Tokenizer | GPT-2 BPE (50,257 vocab, EOT 50,256) via `tiktoken` |
| Embeddings | Tied input/output embeddings (`lm_head.weight = tok_emb.weight`) |

Architecture lives in [`ahsan-pretraining.ipynb`](ahsan-pretraining.ipynb) (`AhsanLM`).

---

## Data mixture

Streamed live from Hugging Face — no multi-terabyte download required.

| Source | Dataset | Config | Field | Token share |
|---|---|---|---|---:|
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `text` | 62% |
| Cosmopedia-v2 | `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `text` | 18% |
| English Wikipedia | `wikimedia/wikipedia` | `20231101.en` | `text` | 5% |
| Python code | `codeparrot/codeparrot-clean` | default | `content` | 10% |
| FineMath 4+ | `HuggingFaceTB/finemath` | `finemath-4plus` | `text` | 5% |

**How the mixture works**

- All five datasets are read with `datasets.load_dataset(..., streaming=True)`.
- Tokens are mixed by a **token-weighted fair queue**: at each pull, the source with the largest deficit `weight × total_tokens_pulled − tokens_taken_from_source` is selected. The percentages are by tokens, not documents.
- Each document is encoded with GPT-2 BPE (`tiktoken.encode_ordinary_batch`), truncated to 100k chars, and followed by an EOT token.
- Tokens form one continuous stream; batches are contiguous windows. Documents are separated by EOT.
- **Validation split:** the first 200 documents of each source are reserved and mixed into a fixed 32,769-token validation set. Training streams `.skip(200)` on every source so there is no overlap.
- A background prefetch thread overlaps HF streaming/tokenization with GPU steps.

> Reproducibility note: the current notebook streams the live dataset revisions on Hugging Face. For exact bitwise reproduction, pin dataset revision hashes before public final release. Check every dataset's license/terms before redistributing raw data.

---

## Pretraining recipe

| Property | Value |
|---|---|
| Target tokens | 2,000,000,000 |
| Optimizer steps | **30,518** |
| Tokens per optimizer step | 65,536 nominal (`8 × 1024 × 8`) |
| Global batch per micro-step | 8 sequences × 1024 tokens (4 seq/GPU with DataParallel) |
| Gradient accumulation | 8 |
| Optimizer | AdamW (β = 0.9, 0.95, weight decay 0.1, eps 1e-8) |
| LR schedule | Warmup 500 steps → cosine to 10% of peak |
| Peak LR | 6e-4 |
| Gradient clipping | 1.0 |
| Precision | FP16 autocast + `GradScaler` (T4 has native FP16 Tensor Cores) |
| Parallelism | `nn.DataParallel` over 2× Tesla T4 (14.6 GB each) |
| Time budget per session | 690 min (~11.5 h); saved cleanly at budget |
| Checkpoints | Every 500 steps (`checkpoint_latest.pt`, overwritten atomically) |
| Model snapshots | Every 5,000 steps (`snapshots/ahsan_step_XXXXX.pt`) |
| Logging | `train.jsonl` every 20 steps + validation every 500 steps |
| Target pretraining compute | ≈ 2.16 × 10¹⁸ FLOPs |

Session-to-session resume is built in: the checkpoint stores model weights, optimizer state, scheduler, GradScaler, `global_step`, and `tokens_seen`. The notebook searches `/kaggle/input` for `checkpoint_latest.pt`, so a resume notebook can mount the previous kernel output via `kernel_sources` without re-uploading weights.

---

## Current status

**As of 1 January 2027**

### Session 1 — COMPLETE (time budget reached)

| Metric | Value |
|---|---:|
| Optimizer steps | **8,087 / 30,518** |
| Tokens processed | **530,054,328 / 2,000,000,000 (26.5%)** |
| Wall time | 690.1 min (11.5 h budget) |
| Avg throughput | 12,802 tok/s |
| Final validation loss (step 8000) | **2.2336** |
| Final validation ppl | **9.33** |
| Stop reason | `time_budget_690min` |

Artifacts saved on Kaggle: `checkpoint_latest.pt` (2.16 GB), `checkpoint_latest.json`, `train.jsonl`, `snapshots/ahsan_step_05000.pt`.

### Session 2 — COMPLETE (time budget reached)

| Metric | Value |
|---|---:|
| Steps this session | **7,494** |
| Total steps | **15,581 / 30,518 (51.1%)** |
| Tokens this session | **491,186,736** |
| Total tokens processed | **1,021,241,064 / 2,000,000,000 (51.1%)** |
| Wall time | 690.1 min (11.5 h budget) |
| Avg throughput | 11,863 tok/s |
| Final validation loss (step 15500) | **2.0281** |
| Final validation ppl | **7.6** |
| Best val loss this session | 2.0142 (step 15000, ppl 7.49) |
| Stop reason | `time_budget_690min` |

Artifacts saved on Kaggle: `checkpoint_latest.pt` (step 15581), `checkpoint_latest.json`, `train.jsonl`, `snapshots/ahsan_step_10000.pt`, `snapshots/ahsan_step_15000.pt`.

### Session 3 — RUNNING

Resumed from step **15581** / 1,021,241,064 tokens in kernel `sadaan1234/ahsan-180m-resume-2` on 2×T4.

### Validation curve

| Step | Val loss | Val ppl |
|---:|---:|---:|
| 500 | 4.6564 | 105.3 |
| 1000 | 3.4568 | 31.7 |
| 1500 | 2.9757 | 19.6 |
| 2000 | 2.8377 | 17.1 |
| 2500 | 2.6733 | 14.5 |
| 3000 | 2.6343 | 13.9 |
| 3500 | 2.5287 | 12.5 |
| 4000 | 2.4426 | 11.5 |
| 4500 | 2.4293 | 11.4 |
| 5000 | 2.3398 | 10.4 |
| 5500 | 2.3247 | 10.2 |
| 6000 | 2.3283 | 10.3 |
| 6500 | 2.2913 | 9.9 |
| 7000 | 2.3080 | 10.1 |
| 7500 | 2.2766 | 9.7 |
| 8000 | 2.2336 | 9.3 |
| 8500 | 2.1953 | 9.0 |
| 9000 | 2.1578 | 8.7 |
| 9500 | 2.1599 | 8.7 |
| 10000 | 2.1404 | 8.5 |
| 10500 | 2.1414 | 8.5 |
| 11000 | 2.1401 | 8.5 |
| 11500 | 2.1020 | 8.2 |
| 12000 | 2.0849 | 8.0 |
| 12500 | 2.0742 | 8.0 |
| 13000 | 2.0371 | 7.7 |
| 13500 | 2.0497 | 7.8 |
| 14000 | 2.0475 | 7.8 |
| 14500 | 2.0222 | 7.6 |
| 15000 | **2.0142** | 7.5 |
| 15500 | 2.0281 | 7.6 |

Smoke sample at step 8087 (`temperature=0.8, top_k=50`, not cherry-picked):

> “Once upon a time, in the land called Mexico, there was a special club called the "Neptune". This club was known as the Neptune. One day, a group of friends came together to enjoy the festivities. Amongst them…”

The base model is still **undertrained by design** relative to modern 135M–270M models that see trillions of tokens. View it as a free-tier-reproducible small base model, not a benchmark contender.

---

## Repository contents

| File | Purpose |
|---|---|
| `ahsan-pretraining.ipynb` | Complete pretraining pipeline (data streaming, model, training loop, validation, checkpointing, snapshots, resume discovery, sample generation) |
| `configs/pretraining.json` | Machine-readable config snapshot of the run |
| `logs/session1_metrics.md` | Validation history + session-1 summary |
| `logs/train_session1.jsonl` | Raw session-1 training/validation/checkpoint events |
| `logs/checkpoint_step8087.json` | Metadata from session-1 final checkpoint |
| `MODEL_CARD.md` | Model card with intended use, limitations, data/license notes |
| `docs/instruction_tuning_plan.md` | Planned SFT/instruction-tuning recipe (SmolTalk + curated mix, TART as optional small math subset) |
| `CITATION.cff` | Citation metadata |
| `LICENSE` | Apache-2.0 (code/weights; upstream dataset licenses apply separately) |

Weights are **not** stored in Git (2+ GB each). Checkpoints live in Kaggle kernel outputs / will be published on Kaggle Models and linked here after final pretraining and SFT.

---

## Reproducing on Kaggle (free 2×T4)

1. Open the Kaggle notebook: `https://www.kaggle.com/code/sadaan1234/ahsan-180m-pretraining` (fork it into your account).
2. Settings: **Accelerator = GPU T4 ×2**, **Internet = On**.
3. The first cell installs `datasets` and `tiktoken` (it deliberately does **not** upgrade `torch`).
4. Set `RUN_MODE = "pilot"` for a quick 24-step smoke test (~1.57M tokens, ~2–3 minutes of GPU time) or `RUN_MODE = "full"` for the 2B-token run.
5. Run all cells. The notebook stops cleanly at the 11.5h session budget and saves `checkpoint_latest.pt`.
6. To continue in a new session, create a new Kaggle notebook with `kernel_sources: ["sadaan1234/ahsan-180m-pretraining"]` (or upload the checkpoint as a private dataset) and run the same notebook — it auto-discovers `checkpoint_latest.pt` under `/kaggle/input` and resumes from the exact step/optimizer state.

Compute reality: at the observed ~12.8k tok/s on 2×T4, 2B tokens takes roughly **43 GPU-hours** (~430k T4-seconds) — i.e. about four 11.5h weekly-quota sessions. Free Kaggle accounts get 30 GPU-hours/week, so the run is intentionally chunked with resumable checkpoints.

---

## Instruction tuning plan (next stage)

The full plan is in [`docs/instruction_tuning_plan.md`](docs/instruction_tuning_plan.md). Short version:

- **Not TART-first.** TART is a math-reasoning dataset; use only ~5% short filtered math examples as auxiliary.
- **Main SFT mixture (~50k–100k examples):**
  - 55–60% SmolTalk (`HuggingFaceTB/smoltalk`) conversations ≤1024 tokens
  - 15–20% UltraChat / OpenHermes subset
  - 15–20% curated micro-tasks (rewriting, summaries, JSON/formatting, simple math/code, Q&A, refusals)
  - 5–10% short code/structured-output tasks
  - ~5% TART short math examples (optional)
- **Format:** plain GPT-2 tokenizer + existing EOT — no vocabulary resize:
  ```text
  User: <prompt>
  Assistant: <response><|endoftext|>
  ```
- **Loss masking:** assistant tokens + EOT only; prompt/system masked (-100).
- **Training:** full fine-tune of 180M on 2×T4; LR ~5e-5, warmup ~100, cosine, 2–3 epochs, effective batch 32–64; ~1–3 GPU-hours; full checkpoints. No QLoRA needed at this scale.
- **Evaluation:** response-only validation loss, small hand-written instruction-following suite, base-LM forgetting check, qualitative sample gallery, honest comparison to SmolLM2-135M-Instruct / Gemma-3-270M-IT.

---

## Limitations (honest)

- Not instruction-tuned yet; raw base model is a next-token predictor.
- 1024-token context and GPT-2 BPE tokenizer.
- 2B-token budget is small; expect fluent basics but weak knowledge/reasoning.
- Data streams live HF revisions; exact bitwise reproduction requires pinning revisions.
- Model/data licenses: upstream datasets carry their own terms (Wikipedia CC BY-SA, FineWeb/Cosmopedia/CodeParrot/FineMath cards, etc.). Audit before redistributing data or weights.
- No benchmark claims until measured and reported.

---

## Roadmap

- [x] Pretraining pipeline (streaming mix, model, DP 2×T4, checkpoints, resume, snapshots)
- [x] Session 1: 530.05M tokens, val ppl 9.33
- [x] Session 2: 1.021B tokens total, val ppl 7.6
- [ ] Complete 2.0B-token pretraining (session 3 running; final session after quota reset)
- [ ] Release base weights (final + intermediate snapshots)
- [ ] SFT / instruction tuning + evaluation
- [ ] Optional ORPO/DPO or math-focused TART fine-tune
- [ ] Publish on Kaggle Models + model card + evaluation report

---

## Links

- **Kaggle pretraining notebook:** https://www.kaggle.com/code/sadaan1234/ahsan-180m-pretraining
- **Kaggle resume notebook:** https://www.kaggle.com/code/sadaan1234/ahsan-180m-resume
- **GitHub:** https://github.com/Muhammad-Sadaan/Ahsan-180M

## Citation

```bibtex
@misc{ahsan180m,
  title  = {Ahsan-180M: A Free-T4-Reproducible Open Small Language Model},
  author = {Muhammad Sadaan},
  year   = {2026},
  note   = {Work in progress; trained from scratch on 2x Tesla T4 via Kaggle},
  url    = {https://github.com/Muhammad-Sadaan/Ahsan-180M}
}
```

## License

Code and model weights: Apache-2.0 (see `LICENSE`). Upstream dataset licenses and terms apply to training data and are acknowledged here; they are not redistributed in this repository.
