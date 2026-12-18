# Training

## Supervised Warm-up

`sft.py` fine-tunes the editor LoRA on the demonstrations from [demos](../demos/README.md). `scripts/warmup.py` runs it with the settings in `configs/warmup.yaml`.

- **Selection.** For each task, at most `demos_per_task` episodes with a reward above `min_reward`, drawn at random so that several layers appear in the training data. The script prints how many selected demonstrations use each layer.
- **Split.** About 10% of the tasks are held out for a validation loss, measured before and after training.
- **Loss.** The mean negative log-probability of the editor's own reply tokens (mask 1), including the `<|im_end|>` that ends each reply. Prompt and observation tokens are not trained.
- **Optimizer.** AdamW on the LoRA parameters, linear warm-up then linear decay, gradient accumulation, and gradient clipping.
- **Output.** The adapter and `warmup_report.json` in `artifacts/warmup/adapter`.
- **Checkpoints.** Every `checkpoint_every` optimizer steps, and when the run is stopped with Ctrl+C, the adapter, optimizer, schedule and loss history are saved to `checkpoint`. Running the script again resumes from the last saved optimizer step, with the same order of demonstrations, so the result is the same as an uninterrupted run.

The kernel is not needed, because the demonstrations already contain their observations.

## Checkpoints

`checkpoint.py` saves and loads the checkpoints of both training stages. A checkpoint is written to a temporary folder and then renamed, so a crash during saving never leaves a broken checkpoint; a finished temporary folder is picked up on the next start. Checkpoints load on the GPU or the CPU, and the GPU random state is restored only when the same GPUs are present.

The evaluation and data scripts (`baseline_rollouts.py`, `make_demos.py`, `reference_lora.py`) append one record per task and skip finished tasks when started again, so a stop loses at most the current task.

## GRPO

`grpo.py` implements the loss of the proposal (Equations 15 to 18). `scripts/train_grpo.py` runs it with the settings in `configs/grpo.yaml`.

- **Start and reference.** The policy starts from the warm-up adapter. A second, frozen copy of the same adapter is loaded as π_ref, so the KL term keeps the policy near the warm-up editor, not near the base model, which cannot edit.
- **Rewards.** Clipped to [−R_c, R_c]. A failed episode, or a non-finite reward, gets −R_c. R_c = 1.15 is the 95th percentile of |reward| over the 1,600 demonstration episodes.
- **Advantages.** Group-relative (Equation 15). A group whose rewards are all equal is skipped and counted in `skipped_groups`.
- **Ratio.** There is one update per rollout batch, so π_old is the current policy and the ratio is exp(log π − stop_gradient(log π)), equal to 1 with the correct gradient. A separate π_old pass is needed only if several updates per batch are added later.
- **Step.** Each step runs `tasks_per_step` groups of `group_size` episodes, accumulates the gradients, clips them, and takes one AdamW step.
- **Output** in `run_dir`: `config.yaml`, `logs/train.jsonl` (one line per step), `logs/episodes.jsonl` (every episode), and `checkpoints/last` (adapter, optimizer, step and RNG states).
- **Checkpoints.** Saved after every `checkpoint_every` steps (1 by default) and when the run is stopped with Ctrl+C. Running the script again resumes from the last completed step. Episodes of an unfinished step are run again and appear twice in `episodes.jsonl`; the later ones belong to the step that was kept.

## Few-shot LoRA Reference

`reference_lora.py` is the normal-training comparison from the evaluation plan: the target is fine-tuned directly with gradient descent on the same few-shot examples the editor sees. `scripts/reference_lora.py` runs it with the settings in `configs/reference_lora.yaml`.

- **Form of the edit.** A rank-8 LoRA (u, v) on every MLP down-projection, added through the kernel's own edit hook. It has the same form and rank limit as an editor edit, so it is scored with the same loss, accuracy and edit statistics.
- **Training.** Adam on u and v only, full batch on the few-shot examples, cross-entropy on the answer tokens. u starts at zero and v at random values (seed 42), as in standard LoRA.
- **Search (`--search`).** Every learning rate in `learning_rates` is run on the first `search_tasks` meta-train tasks, and the held-out loss and accuracy are measured after each number of steps in `checkpoints`. The pair with the highest mean accuracy change is chosen once (ties go to the lower held-out loss) and saved to `search_summary.json`. Accuracy is used because the lowest-loss settings (learning rate 3e-3) made greedy answers wrong on many tasks even though their loss was low.
- **Evaluation.** The chosen pair is applied unchanged to a fixed task set. Each task gives one record in the same format as the editor rollouts, so `scripts/compare_methods.py` can compare it with the editors.
