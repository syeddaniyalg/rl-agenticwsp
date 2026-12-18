# Evaluation

## Phases

| Phase | Data | Purpose |
|---|---|---|
| Periodic, during training | CLINC150 meta-test | Track learning, choose the checkpoint |
| Final, once | CLINC150 test, AG News, TREC, Gemma 3 1B | Answer the three sub-questions |

## Compared Methods

- No edit.
- Untrained editor (same prompt and kernel).
- Trained editor.
- Few-shot LoRA on θ (reference). Uses D_fs only, rank 8 on the same down-projections. Learning rate and number of steps are chosen once by a small search on about 20 meta-train tasks, then frozen.

## Sampling

4 trajectories per task. The mean is reported, and the best of 4 as a secondary number.

## Metrics

| Metric | Role |
|---|---|
| ΔAcc | Primary |
| Mean reward, success rate (R > 0) | Secondary |
| Valid-edit rate | Secondary |
| ‖ΔW‖_F / ‖W‖_F | Edit size |
| Number of edited matrices, effective rank | Edit scope |
| Tool calls per episode | Effort |
| Valid-code rate | Diagnostic |

Results are reported per family, as the mean over tasks with a confidence interval. The comparison with the untrained editor is paired by task.
