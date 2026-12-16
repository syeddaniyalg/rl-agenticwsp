# Results

Copies of the result files from `artifacts/`, which is not tracked. Model weights, adapters and checkpoints are not included.

- **baseline/**: rollouts of the editor on meta-train task 0. `untrained.jsonl` and `check_prompt.*` are the untrained editor (no valid edits). `check_warmup.*` is the editor after the warm-up (8 of 8 valid edits).
- **smoke/**: the first episode smoke test.
- **warmup/**: summaries of the scripted demonstrations (`demos_summary.json` for layers 4 to 22 on 20 tasks, `demos_layers14to21_summary.json` for layers 14 to 21 on 200 tasks) and the supervised warm-up report.
- **grpo/**: the GRPO configuration, the per-step metrics (`train.jsonl`) and every episode (`episodes.jsonl`) of the finished 60-step run. Steps replayed after a restart appear twice; the later line is the one kept.
- **evaluation/**: rollouts of each editor on the fixed meta-test tasks and their comparison (`comparison.json`).
- **reference_lora/**: the learning-rate and step search for the few-shot LoRA reference on meta-train tasks.
- **analysis/**: the behaviour analysis of editor episodes and the Phase A comparisons (see the [experiment program](../notes/.notes/plan/experiments/README.md)).
- **[history.md](history.md)**: a dated record of every result, newest first.
