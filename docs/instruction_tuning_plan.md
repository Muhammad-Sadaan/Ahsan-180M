# Ahsan-180M — Instruction Tuning (SFT) Plan

Goal: turn the Ahsan-180M base model into a **simple, honest, reproducible instruction-following assistant** using only free 2×T4 compute. Not aiming to beat SmolLM2-135M-Instruct or Gemma-3-270M-IT — aiming to complete the open pretrain → SFT → evaluate ladder reproducibly.

## Why not TART-first?

TART (`Xerv-AI/TART`) is a math/reasoning dataset. For a 180M model pretrained on only 2B tokens with a 1024-token context, long CoT math solutions are too hard and too narrow. Using TART as the main SFT data would produce weak math and damage general chat behavior. Use it as an **optional ~5% short math subset**, filtered to ≤1024 tokens.

## Recommended SFT mixture (~50k–100k examples)

| Component | Share | Source | Notes |
|---|---:|---|---|
| Short/medium conversations | 55–60% | `HuggingFaceTB/smoltalk` | Designed for small models; filter to ≤1024 tokens |
| Diverse instructions | 15–20% | UltraChat 200k / OpenHermes subset | Stream + sample ~10k–15k diverse examples |
| Curated micro-tasks | 15–20% | Hand-built (~5k–10k) | Rewriting, summaries, short Q&A, JSON/formatting constraints, simple arithmetic, grammar, polite refusals |
| Simple code & structured output | 5–10% | ~2k–5k short Python/JSON/CSV tasks | Teaches formatting/basic code behavior |
| Math reasoning | ~5% | TART (short ≤1024-token examples), optional | Keep secondary; only if clean |

Hard filters:
- Drop/trim examples whose full chat sequence exceeds 1024 tokens.
- Drop empty/malformed responses; de-duplicate near-identical prompts.
- Pin dataset revisions/hashes for reproducibility; record exact sampling seeds/scripts.
- Audit dataset licenses before redistributing raw SFT data; prefer releasing generating/streaming/filtering scripts + sample IDs.

## Chat template

No vocabulary resize for v1. Keep GPT-2 BPE 50,257 vocab and use the existing EOT token (50,256) as turn end:

```text
User: <prompt>
Assistant: <response><|endoftext|>
```

Multi-turn:

```text
User: <turn 1>
Assistant: <response 1><|endoftext|>
User: <turn 2>
Assistant: <response 2><|endoftext|>
```

Optional system prompt: `System: <text>\nUser: ...`. (Later experiment: add dedicated chat special tokens with embedding resize; not needed for v1.)

## Loss & masking

- Tokenize the full conversation with the template.
- Labels = input_ids shifted by one, with prompt/user/system tokens (and padding) masked to `-100`.
- Train cross-entropy only on **assistant response tokens + EOT** so the model learns both answers and when to stop.

## Training recipe

- Initialize from pretraining checkpoint (`checkpoint_latest.pt`).
- **Full fine-tune** of all 180M parameters on 2×T4 (no QLoRA needed at this scale; LoRA optional for fast ablations).
- Fresh AdamW optimizer (do not carry pretraining optimizer state).
- Starting hyperparameters:
  - max sequence length: 1024
  - epochs: 2–3
  - effective batch: 32–64 conversations (gradient accumulation)
  - LR: 5e-5 (range 3e-5–1e-4), warmup ~100 steps, cosine decay
  - weight decay 0.1, grad clip 1.0, FP16 autocast + GradScaler
  - save checkpoints every ~500 steps; keep best response-only validation loss
- Expected cost: ~20–60M supervised tokens → roughly **1–3 GPU-hours** on 2×T4.

## Evaluation

1. **Response-only validation loss** on held-out SFT examples.
2. **Base-LM forgetting check**: compare pretraining validation loss before/after SFT.
3. **Ahsan-IFEval-lite**: 50–100 hand-written prompts testing format constraints (word limits, bullet lists, JSON validity, simple rewriting, summaries, arithmetic, refusal behavior), scored pass/fail.
4. **Small standard benchmarks** if feasible: LAMBADA, PIQA, ARC-Easy, HellaSwag, BLiMP.
5. **Qualitative sample gallery** with fixed prompts, no cherry-picking; document failures.
6. Honest reference comparisons to SmolLM2-135M-Instruct and Gemma-3-270M-IT with compute disclaimer.

## After SFT v1

- Optional preference tuning (ORPO/DPO) on 2k–5k clean preference pairs if SFT is stable.
- Optional math-focused continuation with TART / MetaMath-style data if v1 shows basic math ability.
- Release: base weights + intermediate snapshots + SFT weights + data scripts + eval results + model card.

## Release checklist

- [ ] License audit for all datasets (pretraining + SFT)
- [ ] Pin revisions and seeds in scripts
- [ ] Remove any API keys/secrets from notebooks/files
- [ ] Model card with intended use, limitations, safety notes
- [ ] Reproducible evaluation command/results
- [ ] Honest compute table (GPU hours, tokens, FLOPs, cost = free tier)
