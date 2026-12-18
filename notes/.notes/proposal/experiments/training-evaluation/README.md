# Training and Evaluation

Proposal Sections 5.4 to 5.6 (PDF page 7).

## Training (Section 5.4)

- Train `Qwen3.5-9B` on the task domain with the GRPO objective (see [Objective](../../methodology/objective/README.md)), using LoRA updates of $\phi$.
- Each step uses a batch of meta-train tasks with $S$ trajectories per task.
- Main question at this stage: does RL help at all. The trained editor is compared with the same editor before training, with the same kernel and prompt.
- Tracked during training: the reward and the rate of valid edits.

## Baselines (Section 5.5)

All evaluations use meta-test tasks only.

| Baseline | Description |
|---|---|
| No edit | $\theta$ unchanged |
| Untrained editor | Same editor before RL, same kernel |
| Few-shot LoRA (optional reference) | LoRA fine-tuning of $\theta$ on $D_{fs}$ |

## Evaluations

| # | Sub-question | Tasks | Base model |
|---|---|---|---|
| 1 | Learnability (unseen similar tasks) | New CLINC150 tasks with new class subsets and codes, built from held-out intents | `Qwen3.5-0.8B` |
| 2 | Task generalization | AG News and TREC tasks built the same way | `Qwen3.5-0.8B` |
| 3 | Weight-space awareness | Same held-out CLINC150 tasks as in (1), so only the model family changes | Gemma 3 1B, editor not retrained |

## Metrics (Section 5.6)

| Metric | Definition |
|---|---|
| Held-out accuracy | Exact match of the code for $\theta_*$ compared with $\theta$, and the improvement $\Delta \mathrm{Acc}$ |
| Held-out cross-entropy | $\mathcal{L}_{CE}(\theta_*; D_{ho})$, the mean reward $R$, and the fraction of edits with $R > 0$ |
| Valid-edit rate | Fraction of trajectories whose code runs and produces a valid edit |
| Edit cost | Relative size $\lVert \Delta W \rVert_F / \lVert W \rVert_F$, fraction of parameters changed, and tool calls per episode |
