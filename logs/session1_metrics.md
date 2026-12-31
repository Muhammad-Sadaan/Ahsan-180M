# Session 1 — Pretraining Metrics

- **Kernel:** `sadaan1234/ahsan-180m-pretraining` (version 3)
- **Hardware:** 2× NVIDIA Tesla T4 (14.6 GB each)
- **Status:** COMPLETE (stopped by 690-minute time budget)
- **Steps:** 8,087 / 30,518
- **Tokens:** 530,054,328 / 2,000,000,000 (26.5%)
- **Wall time:** 690.1 min
- **Average throughput:** 12,802 tok/s
- **Final val loss (step 8000):** 2.2335739135742188
- **Final val ppl (step 8000):** 9.333162460857327

## Validation history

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

Raw training/validation events are included in `logs/train_session1.jsonl` (90 KB). This file summarizes the validation events parsed from the completed session log.

## End-of-session smoke sample

Prompt: `"Once upon a time"` | `temperature=0.8`, `top_k=50`, `max_new_tokens=48`

> Once upon a time, in the land called Mexico, there was a special club called the "Neptune". This club was known as the Neptune.
>
> One day, a group of friends came together to enjoy the festivities. Amongst them

## Artifacts

- `checkpoint_latest.pt` (~2.16 GB, step 8087, includes model/optimizer/scheduler/scaler/step/tokens/val_loss)
- `checkpoint_latest.json`
- `train.jsonl`
- `ahsan_step_05000.pt` (~889 MB model-only snapshot)
