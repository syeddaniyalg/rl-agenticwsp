# Task Training

Proposal Section 4.7 (PDF page 5).

- Episodes are drawn from a distribution of related tasks $p(\mathcal{T})$.
- $p(\mathcal{T})$ is split into **meta-train** and **meta-test** tasks.
- Training optimizes $J(\phi)$ over meta-train tasks only.
- During training, $D_{ho}$ supplies the reward, so it acts as training feedback for the editor. It is not a clean test set for meta-train tasks.
- Generalization of the editing policy is therefore measured only on meta-test tasks, whose data is never used for rewards or updates.

How tasks are built and which datasets feed each split is in [Tasks](../../experiments/tasks/README.md).
