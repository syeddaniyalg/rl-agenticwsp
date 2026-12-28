# Run times

This file lists how long each method took per task, as recorded in the result files on 2026-12-28.

## What the numbers mean

- **What was recorded.** Every result file in `results/evaluation/` stores a `seconds` value for each task.
- **What the time covers.** It is wall-clock time from the start to the end of that task. It includes scoring the target before and after the edit, so it is not pure GPU time. No file records GPU time on its own.
- **How it is measured.**
  - In-context learning (ICL) and LoRA: `time.perf_counter()` around the whole task (`scripts/icl_baseline.py`, `scripts/reference_lora.py`).
  - The editor and the scripted recipe: the episode runner's time for the whole group of sessions of a task (`scripts/baseline_rollouts.py`, `scripts/make_demos.py`).
- **Machines.** The PC has an RTX 5060 Ti 16 GB. The Mac runs on Apple MPS. Times from the two machines are not directly comparable.
- **Columns.**
  - "Tries" is the number of sessions per task.
  - "Per try" is the time per task divided by the number of tries. It is rounded.
  - "Tokens" is the mean number of tokens generated per try.
  - "Tool calls" is the mean number of code cells per try.
- **Selections.** The `*_select` methods reuse the sessions above, so they cost no extra time and are not listed.

## 1. Qwen3.5-0.8B target, PC

### CLINC150, 50 test tasks

| Method | Tries | Mean s per task | Median s | Per try | Total h | Tokens | Tool calls | Source |
|---|---|---|---|---|---|---|---|---|
| ICL | 1 | 8.2 | 7.9 | 8 | 0.11 | n/a | n/a | `phase_b/clinc_icl.jsonl` |
| LoRA, layer 18 | 1 | 20.2 | 19.6 | 20 | 0.28 | n/a | n/a | `phase_b/clinc_reference_lora_layer18.jsonl` |
| LoRA, 24 layers | 1 | 52.6 | 49.9 | 53 | 0.73 | n/a | n/a | `phase_b/clinc_reference_lora.jsonl` |
| Scripted recipe (8 layers) | 8 | 59.1 | 56.4 | 7 | 0.82 | 811 | 4.00 | `phase_b/clinc_scripted.jsonl` |
| Old warm-up editor | 4 | 146.8 | 121.7 | 37 | 2.04 | 920 | 4.37 | `phase_b/clinc_warmup.jsonl` |
| Old GRPO editor | 4 | 146.2 | 119.3 | 37 | 2.03 | 916 | 4.25 | `phase_b/clinc_grpo.jsonl` |
| Warm-up editor (`down_proj`) | 4 | 156.5 | 130.9 | 39 | 2.17 | 893 | 4.28 | `phase_c/qwen50_warmup_down_proj.jsonl` |
| GRPO editor (`down_proj`) | 4 | 164.4 | 139.6 | 41 | 2.28 | 920 | 4.28 | `phase_c/qwen50_grpo_down_proj.jsonl` |

### TREC, 50 test tasks

| Method | Tries | Mean s per task | Median s | Per try | Total h | Tokens | Tool calls | Source |
|---|---|---|---|---|---|---|---|---|
| ICL | 1 | 14.2 | 14.0 | 14 | 0.20 | n/a | n/a | `phase_b/trec_icl.jsonl` |
| LoRA, layer 18 | 1 | 28.6 | 28.5 | 29 | 0.40 | n/a | n/a | `phase_b/trec_reference_lora_layer18.jsonl` |
| LoRA, 24 layers | 1 | 74.9 | 74.8 | 75 | 1.04 | n/a | n/a | `phase_b/trec_reference_lora.jsonl` |
| Scripted recipe (8 layers) | 8 | 80.1 | 79.4 | 10 | 1.11 | 876 | 4.00 | `phase_b/trec_scripted.jsonl` |
| Old warm-up editor | 4 | 245.3 | 167.0 | 61 | 3.41 | 1,317 | 5.17 | `phase_b/trec_warmup.jsonl` |
| Old GRPO editor | 4 | 231.2 | 150.3 | 58 | 3.21 | 1,207 | 4.79 | `phase_b/trec_grpo.jsonl` |
| Warm-up editor (`down_proj`) | 4 | 237.6 | 171.2 | 59 | 3.30 | 1,289 | 5.30 | `phase_f/trec_warmup_down_proj.jsonl` |
| GRPO editor (`down_proj`) | 4 | 280.4 | 180.2 | 70 | 3.89 | 1,431 | 5.39 | `phase_f/trec_grpo_down_proj.jsonl` |

### AG News, 50 test tasks

| Method | Tries | Mean s per task | Median s | Per try | Total h | Tokens | Tool calls | Source |
|---|---|---|---|---|---|---|---|---|
| ICL | 1 | 17.7 | 17.1 | 18 | 0.25 | n/a | n/a | `phase_b/ag_news_icl.jsonl` |
| LoRA, layer 18 | 1 | 27.8 | 27.2 | 28 | 0.39 | n/a | n/a | `phase_b/ag_news_reference_lora_layer18.jsonl` |
| LoRA, 24 layers | 1 | 72.1 | 70.8 | 72 | 1.00 | n/a | n/a | `phase_b/ag_news_reference_lora.jsonl` |
| Scripted recipe (8 layers) | 8 | 88.9 | 89.4 | 11 | 1.23 | 1,108 | 4.00 | `phase_b/ag_news_scripted.jsonl` |
| Old warm-up editor | 4 | 474.1 | 500.8 | 119 | 6.59 | 2,146 | 5.94 | `phase_b/ag_news_warmup.jsonl` |
| Old GRPO editor | 4 | 276.7 | 229.4 | 69 | 3.84 | 1,489 | 4.72 | `phase_b/ag_news_grpo.jsonl` |
| Warm-up editor (`down_proj`) | 4 | 462.0 | 443.3 | 116 | 6.42 | 2,072 | 5.78 | `phase_f/ag_news_warmup_down_proj.jsonl` |
| GRPO editor (`down_proj`) | 4 | 390.5 | 282.0 | 98 | 5.42 | 1,765 | 5.23 | `phase_f/ag_news_grpo_down_proj.jsonl` |

## 2. Gemma 3 1B target, CLINC150, 50 test tasks

| Method | Machine | Tries | Mean s per task | Median s | Per try | Total h | Tokens | Tool calls | Source |
|---|---|---|---|---|---|---|---|---|---|
| ICL | Mac | 1 | 42.9 | 41.1 | 43 | 0.60 | n/a | n/a | `phase_c/gemma50_icl.jsonl` |
| LoRA, 26 layers | Mac | 1 | 239.4 | 242.8 | 239 | 3.32 | n/a | n/a | `phase_c/gemma50_reference_lora.jsonl` |
| Scripted recipe (8 layers) | UNKNOWN | 8 | 258.3 | 247.9 | 32 | 3.59 | 812 | 4.00 | `phase_c/gemma50_scripted_down_proj_output.jsonl` |
| Warm-up editor (`down_proj`) | PC | 4 | 183.5 | 143.4 | 46 | 2.55 | 935 | 4.42 | `phase_c/gemma50_warmup_down_proj.jsonl` |
| GRPO editor (`down_proj`) | PC | 4 | 174.1 | 141.9 | 44 | 2.42 | 945 | 4.36 | `phase_c/gemma50_grpo_down_proj.jsonl` |

The machine for each row is taken from `results/history.md` (2026-12-25 entry for ICL and LoRA) and `artifacts/runs/phase_c_pc.log` (for the editors). The machine for the scripted recipe was not found.

## 3. Phase C size-rule check (20 meta-test tasks, Mac)

| Method | Tries | Mean s per task | Median s | Total h | Source |
|---|---|---|---|---|---|
| Qwen, recipe, new size rule | 8 | 487.7 | 373.1 | 2.71 | `phase_c/qwen_scripted_down_proj_output.jsonl` |
| Gemma, recipe, old size rule | 8 | 301.4 | 253.1 | 1.67 | `phase_c/gemma_scripted_layer_output.jsonl` |
| Gemma, recipe, new size rule | 8 | 245.7 | 209.6 | 1.36 | `phase_c/gemma_scripted_down_proj_output.jsonl` |

These ran on the Mac (`phase_c.out` and `phase_c_qwen.out` show the MPS device). The Qwen recipe takes 488 s per task here against 59 s on the PC.

## 4. One-time training costs

These are paid once and reused for every test task.

| Run | Time | Source |
|---|---|---|
| Warm-up, old size rule | 34.7 min | `artifacts/warmup/adapter/warmup_report.json` |
| Warm-up, `down_proj`, seed 42 / 43 / 44 | 35.0 / 32.2 / 34.2 min | `artifacts/warmup_down_proj*/adapter/warmup_report.json` |
| GRPO, old size rule, 60 steps | 8.92 h | `artifacts/runs/grpo/logs/train.jsonl` |
| GRPO, `down_proj`, seed 42 / 43 / 44, 60 steps | 8.81 / 9.74 / 10.16 h | `artifacts/runs/grpo_down_proj*/logs/train.jsonl` |
| GRPO, 120 steps (continues seed 42) | 18.83 h in total, about 10 h for steps 61 to 120 | `artifacts/runs/grpo_down_proj_120/logs/train.jsonl` |
| GRPO, accuracy reward, 60 steps | 9.65 h | `artifacts/runs/grpo_accuracy/logs/train.jsonl` |
| Scripted demonstrations (1,600 episodes) | NOT FOUND as one number | `artifacts/runs/phase_c_pc.log` (start and end lines only) |
| LoRA learning-rate and step search (20 tasks) | NOT FOUND as one number | `artifacts/runs/gemma.log`, `artifacts/runs/phase_a.log` (start and end lines only) |

- **GRPO hours** are the sum of the per-step `seconds` in `train.jsonl`. Time lost to crashes and restarts is not included.
- **The old GRPO log** has 66 rows because some steps were repeated after a resume.

## 5. Summary in plain words

- **ICL is the fastest method** on every dataset: 8 to 18 s per task on Qwen.
- **One editor try costs about as much as LoRA on all layers.**
  - On CLINC, one try takes 37 to 41 s, against 53 s for LoRA on all layers and 20 s for LoRA on layer 18.
  - The editor uses 4 tries per task, so it is the slowest method per task.
- **Most of the editor's time is spent generating code with the 9B model.** The time per try grows with the number of tokens it writes. AG News sessions are the longest, with about 2,000 tokens and the most tool calls.
- **The scripted recipe is cheap.** It takes 7 to 11 s per try, because it writes no code with a language model.
- **The editor also has a one-time training cost** of about 35 minutes of warm-up plus 9 to 10 hours of GRPO. ICL needs no training. LoRA needs only its one-time setting search.

## 6. Not covered

- **Locality runs:** `results/evaluation/phase_d/`, `phase_g/` and `phase_h/` also store `seconds`, but they are not averaged here.
- **Seed runs:** the Phase E seed 43 and 44 evaluations and the Phase I evaluation are not listed. Their files have the same field.
- **GPU memory and power:** neither was recorded.
