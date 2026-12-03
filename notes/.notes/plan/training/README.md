# Training

GRPO as in the proposal (Section 4.6), set up for stability.

| Setting | Value |
|---|---|
| Updates per rollout batch | 1 (on-policy) |
| Clipping ε_c | 0.2 (safety net only) |
| Sampling | Temperature 1.0, no top-p or top-k |
| Group size S | 8 |
| Tasks per step | 2, by gradient accumulation (one group at a time) |
| Learning rate | 1e-5, constant |
| Gradient clipping | 1.0 |
| KL weight β | 0.04 |
| Advantage | Proposal Eq. 15 |
| Groups with σ_R = 0 | Skipped; their share is logged |
| Reward | Clipped to [−R_c, R_c] |
| R_fail | −R_c |
| R_c | Set from the smoke-test reward distribution |

## Failure

- R_fail applies if no edit is applied by the end of the episode, or if the edited model gives NaN or inf.
- Reaching H_max or the token cap is not a failure. The edits made so far count.

## Open

- The interval for periodic evaluation.
- S and tasks per step may shrink after the pilot if a step is too slow for the quota.
