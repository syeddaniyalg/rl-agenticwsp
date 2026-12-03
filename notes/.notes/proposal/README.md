# Proposal Notes

Structured notes on the project proposal, "Learning to Edit Weights: Reinforcement Learning for Agentic Weight-Space Programming" ([atml_proposal.pdf](../resources/atml_proposal.pdf), 8 pages). The proposal is the foundation of the project. Each page below follows it closely and gives the PDF page of every part, so the source can be found quickly.

## Sections

- **[Overview](overview/README.md)**: prior work, the gap the project addresses, the research question and its three sub-questions, the limitations and the conclusion.
- **[Architecture](architecture/README.md)**: the components of the system, how data, edits and rewards move between them, and which component sees which data.
- **[Methodology](methodology/README.md)**: the formal reinforcement learning problem: the environment, the objective (reward, policy gradient, GRPO), and training across tasks.
- **[Experimental Design](experiments/README.md)**: the models, the task construction and datasets, the kernel framework, training, evaluation and metrics.
- **[Notation](notation/README.md)**: every symbol in the proposal, with its meaning and the place it is defined.

## Section Map

| Proposal section | Title | PDF page | Notes page |
|---|---|---|---|
| 1 | Background | 1 | [Overview](overview/README.md) |
| 2 | Research Question | 1-2 | [Overview](overview/README.md) |
| 3 | Architecture | 2 | [Architecture](architecture/README.md) |
| 4.1 | Problem Setting | 2-3 | [Environment](methodology/environment/README.md) |
| 4.2 | Kernel and Action Space | 3 | [Environment](methodology/environment/README.md) |
| 4.3 | Episode Flow | 3 | [Environment](methodology/environment/README.md) |
| 4.4 | The Non-Differentiability Problem | 4 | [Objective](methodology/objective/README.md) |
| 4.5 | Reward and Policy-Gradient Objective | 4 | [Objective](methodology/objective/README.md) |
| 4.6 | GRPO and Relative Reward Objective | 4-5 | [Objective](methodology/objective/README.md) |
| 4.7 | Training Across Tasks | 5 | [Task Training](methodology/task-training/README.md) |
| 5.1 | Models | 5 | [Models](experiments/models/README.md) |
| 5.2 | Tasks and Datasets | 6 | [Tasks](experiments/tasks/README.md) |
| 5.3 | Kernel and Agentic Framework Design | 6 | [Framework](experiments/framework/README.md) |
| 5.4 | Training | 7 | [Training and Evaluation](experiments/training-evaluation/README.md) |
| 5.5 | Evaluation | 7 | [Training and Evaluation](experiments/training-evaluation/README.md) |
| 5.6 | Metrics | 7 | [Training and Evaluation](experiments/training-evaluation/README.md) |
| 6 | Limitations | 7 | [Overview](overview/README.md) |
| 7 | Conclusion | 7-8 | [Overview](overview/README.md) |
| - | References | 8 | [Overview](overview/README.md) |
