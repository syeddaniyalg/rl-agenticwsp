# Training

## Supervised Warm-up

`sft.py` fine-tunes the editor LoRA on the demonstrations from [demos](../demos/README.md). `scripts/warmup.py` runs it with the settings in `configs/warmup.yaml`.

- **Selection.** For each task, at most `demos_per_task` episodes with a reward above `min_reward`, drawn at random so that several layers appear in the training data. The script prints how many selected demonstrations use each layer.
- **Split.** About 10% of the tasks are held out for a validation loss, measured before and after training.
- **Loss.** The mean negative log-probability of the editor's own reply tokens (mask 1), including the `<|im_end|>` that ends each reply. Prompt and observation tokens are not trained.
- **Optimizer.** AdamW on the LoRA parameters, linear warm-up then linear decay, gradient accumulation, and gradient clipping.
- **Output.** The adapter and `warmup_report.json` in `artifacts/warmup/adapter`.

The kernel is not needed, because the demonstrations already contain their observations.

## GRPO

`grpo.py` implements the loss of the proposal (Equations 15 to 18). `scripts/train_grpo.py` runs it with the settings in `configs/grpo.yaml`.

- **Start and reference.** The policy starts from the warm-up adapter. A second, frozen copy of the same adapter is loaded as π_ref, so the KL term keeps the policy near the warm-up editor, not near the base model, which cannot edit.
- **Rewards.** Clipped to [−R_c, R_c]. A failed episode, or a non-finite reward, gets −R_c. R_c = 1.15 is the 95th percentile of |reward| over the 1,600 demonstration episodes.
- **Advantages.** Group-relative (Equation 15). A group whose rewards are all equal is skipped and counted in `skipped_groups`.
- **Ratio.** There is one update per rollout batch, so π_old is the current policy and the ratio is exp(log π − stop_gradient(log π)), equal to 1 with the correct gradient. A separate π_old pass is needed only if several updates per batch are added later.
- **Step.** Each step runs `tasks_per_step` groups of `group_size` episodes, accumulates the gradients, clips them, and takes one AdamW step.
- **Output** in `run_dir`: `config.yaml`, `logs/train.jsonl` (one line per step), `logs/episodes.jsonl` (every episode), and `checkpoints/last` (adapter, optimizer, step and RNG states). The checkpoint is written to a temporary folder first and then renamed. Running the script again resumes from it.
