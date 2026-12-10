# Result History

A dated record of every result, newest first. New results are added at the top and older entries are never changed, so the history of the project stays visible. The source file of each number is given in brackets.

## Summary Table

| Date | Stage | Editor | Tasks | Episodes | Valid edits | Accuracy change | Mean reward |
|---|---|---|---|---|---|---|---|
| 2026-12-10 | Gemma 3 1B transfer | Few-shot LoRA reference (no editor) | 20 meta-test | 20 | 100% | +0.53 | 5.71 |
| 2026-12-10 | Gemma 3 1B transfer | GRPO | 20 meta-test | 80 | 95.0% | −0.07 | −3.05 |
| 2026-12-10 | Gemma 3 1B transfer | Warm-up | 20 meta-test | 80 | 96.3% | −0.09 | −3.66 |
| 2026-12-09 | Meta-test evaluation | Few-shot LoRA reference (no editor) | 20 meta-test | 20 | 100% | +0.44 | −0.37 |
| 2026-12-09 | Meta-test evaluation | GRPO | 20 meta-test | 80 | 98.8% | +0.37 | 0.21 |
| 2026-12-09 | Meta-test evaluation | Warm-up | 20 meta-test | 80 | 90.0% | +0.37 | 0.44 |
| 2026-12-06 | GRPO training, 60 steps | Warm-up, then GRPO | 120 meta-train | 960 | 98.8% | +0.45 (valid edits) | 0.45 (clipped) |
| 2026-12-05 | Warm-up check | After warm-up | 1 meta-train | 8 | 100% | +0.39 | 0.03 |
| 2026-12-05 | Supervised warm-up | Trained on 396 demonstrations | 200 | n/a | n/a | n/a | n/a |
| 2026-12-05 | Scripted demonstrations | Hand-written policy | 200 meta-train | 1,600 | 100% | +0.40 | n/a |
| 2026-12-05 | Untrained editor check | Untrained | 1 meta-train | 8 | 0% | 0 | n/a |
| 2026-12-05 | Untrained editor baseline | Untrained | 1 meta-train | 8 | 0% | 0 | n/a |

Accuracy change is the accuracy of the edited target on the held-out examples minus the accuracy of the unedited target, on a scale from 0 to 1.

## 2026-12-10: Gemma 3 1B Transfer [evaluation/gemma_comparison.json]

- **Setup.** The same 20 `clinc150_meta_test` tasks with Gemma 3 1B as the target, a model the editors never saw in training. The editors are the ones trained on Qwen3.5-0.8B, with 4 episodes per task. The LoRA reference was searched again on Gemma (learning rate 3e-4, 200 steps) [reference_lora_gemma/search_summary.json]. The unedited Gemma answers the first listed code almost always (mean accuracy 0.23, mean held-out loss 6.5), so rewards are on a larger scale than with Qwen and are not comparable across targets.

| Method | Accuracy change | Best of 4 | Valid edits | Reward > 0 | Reward of valid edits | Relative norm |
|---|---|---|---|---|---|---|
| Warm-up editor | −0.086 ± 0.081 | +0.062 ± 0.111 | 96.3% | 32.5% | −3.66 ± 2.12 | 3.8 million (mean) |
| GRPO editor | −0.070 ± 0.095 | +0.048 ± 0.121 | 95.0% | 25.0% | −3.05 ± 1.89 | 898 ± 298 |
| Few-shot LoRA | +0.531 ± 0.077 | +0.531 ± 0.077 | 100% | 100% | 5.71 ± 0.97 | 0.007 |

- **Paired differences against the warm-up editor.** GRPO: accuracy change +0.016 ± 0.058. LoRA: accuracy change +0.617 ± 0.073.
- **Reading.** Neither editor transfers to Gemma: their edits are valid but lower accuracy on average, while ordinary LoRA training on the same examples works well. The edits are also far too large: their norm is hundreds to millions of times the norm of the edited weights, against about 0.4 with Qwen.
- **Cause (checked on CPU, 2026-12-10).** In 79 of 80 Gemma episodes (and 158 of 160 Qwen episodes), the editor sets the size of its edit from the norm of the layer output, a step copied from the scripted demonstrations. In Qwen this norm is small (0.7 to 16 across layers). In Gemma the layer output is the residual stream, which grows to 300 to 9,600, while the `down_proj` inputs and weights have about the same scale as in Qwen. On layer 19 of the first meta-test task, the residual norm is 7,990 but the `down_proj` output norm is only 4.3. The same edit direction gave these held-out results:

| Edit size taken from | Factor | Held-out loss | Accuracy |
|---|---|---|---|
| No edit | n/a | 7.75 | 0.33 |
| Residual norm (the editor's choice) | 0.25 / 1 / 4 | 17.6 / 17.6 / 17.6 | 0.00 |
| `down_proj` output norm | 0.25 | 4.53 | 0.37 |
| `down_proj` output norm | 1 | 5.58 | 0.40 |
| `down_proj` output norm | 4 | 15.58 | 0.03 |

  The editor's edits are therefore about 1,900 times too strong for Gemma. Their effect is saturated, which is why the editor's own search over factors 0.25 to 4 always returned the same support loss. The editors learned a recipe whose scale rule holds only for Qwen. This is one task and one layer, so it shows the mechanism, not its size across all tasks.

## 2026-12-09: Meta-Test Comparison [evaluation/comparison.json]

- **Setup.** The first 20 tasks of `clinc150_meta_test`, which were never seen in training. Each editor ran 4 episodes per task with the target Qwen3.5-0.8B. The reference trains a rank-8 LoRA on all 24 `down_proj` layers on the few-shot examples only, with the learning rate and number of steps chosen on 20 meta-train tasks (learning rate 1e-4, 200 steps). Accuracy change counts an invalid edit as 0. The ± values are 95% intervals over tasks.

| Method | Accuracy change | Best of 4 | Valid edits | Reward > 0 | Reward of valid edits | Matrices edited | Relative norm |
|---|---|---|---|---|---|---|---|
| Warm-up editor | +0.370 ± 0.065 | +0.514 ± 0.056 | 90.0% | 83.8% | 0.44 ± 0.10 | 1 | 0.39 |
| GRPO editor | +0.369 ± 0.066 | +0.484 ± 0.064 | 98.8% | 86.3% | 0.21 ± 0.35 | 1 | 0.40 |
| Few-shot LoRA | +0.441 ± 0.067 | +0.441 ± 0.067 | 100% | 30.0% | −0.37 ± 0.34 | 24 | 0.01 |

- **Paired differences against the warm-up editor.** GRPO: accuracy change −0.001 ± 0.060, best of 4 −0.030 ± 0.035. LoRA: accuracy change +0.070 ± 0.069, best of 4 −0.073 ± 0.065. None of these differences is clearly different from zero.
- **Reading.** GRPO raised the share of valid edits from 90.0% to 98.8% but did not raise accuracy. Its mean reward fell because a few edits were very harmful (lowest reward −4.84). The LoRA reference has a slightly higher mean accuracy change, but its held-out loss usually rises (reward > 0 in only 30% of tasks), so it reaches correct greedy answers while becoming overconfident on wrong ones. The best of four editor episodes beats LoRA on average.
- **Search note.** The settings with the lowest held-out loss (learning rate 3e-3) lowered accuracy by 0.25, so the reference is chosen by accuracy change instead [reference_lora/search_summary.json].

## 2026-12-09: Kernel Lockdown

Not a result, but it changes the conditions for every later result. The kernel now refuses system commands, file access, network access and hidden Python attributes (see [kernel/README.md](../kernel/README.md)). All 4,309 parsable cells from the GRPO run still pass the new check. During GRPO, one episode (step 30) used `open` and `exec` to write files; such cells now fail. Results from before this date were produced without the lockdown.

## 2026-12-06: GRPO Training [grpo/train.jsonl, grpo/episodes.jsonl]

- **Setup.** 60 steps, 2 tasks per step, 8 episodes per task, learning rate 1e-5, KL weight 0.04, rewards clipped to ±1.15. Started from the warm-up adapter, which was also the KL reference.
- **Time.** 8.9 hours of training (about 9 minutes per step), from 2026-12-05 to 2026-12-06. The process stopped twice without an error (after steps 33 and 53) and was resumed from the last checkpoint. The replayed steps gave the same rewards, so resuming is exact.
- **Totals.** 960 episodes, 948 valid (98.8%). All 12 failures were episodes without an edit. 3 of 120 groups were skipped because all their rewards were equal.
- **Mean per step.** Reward 0.45 (range −0.62 to 0.91), accuracy change of valid edits +0.45 (range +0.03 to +0.75), KL 0.0035 (maximum 0.009).

| Steps | Reward | Accuracy change | KL | Valid |
|---|---|---|---|---|
| 1–10 | 0.38 | +0.41 | 0.0009 | 99.4% |
| 11–20 | 0.53 | +0.48 | 0.0022 | 100% |
| 21–30 | 0.53 | +0.50 | 0.0048 | 98.8% |
| 31–40 | 0.51 | +0.47 | 0.0051 | 96.9% |
| 41–50 | 0.31 | +0.38 | 0.0045 | 99.4% |
| 51–60 | 0.44 | +0.44 | 0.0034 | 99.4% |

- **Reading.** The reward rose over the first 20 steps and then stayed flat. Each step uses new tasks of different difficulty, so these numbers are noisy. Whether GRPO improved on the warm-up editor is decided by the fixed meta-test evaluation, not by these numbers.

## 2026-12-05: Warm-up Check [baseline/check_warmup_summary.json]

- The editor after the warm-up, on meta-train task 0, 8 episodes.
- 8 of 8 valid edits, every episode ended with `final_edit`, 4 tool calls per episode.
- Accuracy change +0.39. Reward of valid edits: mean 0.03, median 0.18, 75% positive.
- 164 seconds per group of 8, compared with 1,352 seconds for the untrained editor.

## 2026-12-05: Supervised Warm-up [warmup/warmup_report.json]

- 356 training and 40 validation demonstrations (at most 2 per task with reward above 0.2, split by task).
- Validation loss 0.997 before and 0.0099 after one epoch. Training took 35 minutes.

## 2026-12-05: Scripted Demonstrations [warmup/demos_summary.json, warmup/demos_layers14to21_summary.json]

- **First run.** 20 tasks, layers 4 to 22. Only layers 16 and later helped clearly (accuracy change about +0.5 at layer 16, below +0.06 at layers 4 to 13).
- **Main run.** 200 tasks, layers 14 to 21, 1,600 episodes. 100% valid, 90.2% with positive reward, accuracy change +0.40 on average and +0.56 for the best episode of each task. Layers 15 to 18 were the best (accuracy change about +0.41 to +0.47).

## 2026-12-05: Untrained Editor [baseline/untrained.jsonl, baseline/check_prompt_summary.json]

- 8 episodes on meta-train task 0 with the first prompt, then 8 more with the improved prompt (16 in total).
- No valid edit in any episode. Episodes ended by reaching the step limit or the token limit.
- About 22 minutes per group of 8.
- This result is the reason the supervised warm-up was added before GRPO.
