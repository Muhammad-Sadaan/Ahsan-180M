# Session 2 — Pretraining Metrics

- **Kernel:** `sadaan1234/ahsan-180m-resume` (version 1; resumed from session-1 checkpoint at step 8087)
- **Hardware:** 2× NVIDIA Tesla T4
- **Status:** COMPLETE (stopped by 690-minute time budget)
- **Steps this session:** 7,494
- **Total steps:** 15,581 / 30,518 (51.1%)
- **Tokens this session:** 491,186,736
- **Total tokens seen:** 1,021,241,064 / 2,000,000,000 (51.1%)
- **Wall time:** 690.1 min
- **Average throughput:** 11,863 tok/s
- **Final val loss (step 15500):** 2.028069496154785
- **Final val ppl (step 15500):** 7.6
- **Best val loss this session:** 2.0142 (step 15000, ppl 7.49)
- **Stop reason:** `time_budget_690min`

## Validation history (session 2)

| Step | Val loss | Val ppl |
|---:|---:|---:|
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
| 15000 | 2.0142 | 7.5 |
| 15500 | 2.0281 | 7.6 |

## Artifacts

- `checkpoint_latest.pt` (~2.16 GB, final step 15581, full resumable state)
- `checkpoint_latest.json`
- `train.jsonl`
- `snapshots/ahsan_step_10000.pt` (~685 MB model-only)
- `snapshots/ahsan_step_15000.pt` (~685 MB model-only)
