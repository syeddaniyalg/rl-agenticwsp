# Methodology

Proposal Section 4 (PDF pages 2-5). Weight-space programming is formalized as an episodic reinforcement learning problem. The editor programs the base model's weights through a Python kernel and is rewarded by the measured improvement of the edited model on held-out examples.

## Subsections

- **[Environment](environment/README.md)**: the problem setting, data split, kernel, action space and episode flow (Sections 4.1 to 4.3, Equations 1 to 4).
- **[Objective](objective/README.md)**: why the pipeline is not differentiable, the reward, the policy-gradient objective, and the final GRPO loss (Sections 4.4 to 4.6, Equations 5 to 18).
- **[Task Training](task-training/README.md)**: the task distribution and the split into meta-train and meta-test tasks (Section 4.7).
