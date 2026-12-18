# Experiment Plan

Decisions agreed with the user, building on the [proposal](../proposal/README.md). Only settled points are recorded. Open points are marked as open.

## Sections

- **[Data](data/README.md)**: datasets, task sampling, shots per class, splits and seed.
- **[Kernel](kernel/README.md)**: execution model, gradient rule, API, edit form and precision.
- **[Editor](editor/README.md)**: editor model, quantization, LoRA and GPU layout.
- **[Training](training/README.md)**: GRPO configuration, reward and failure definition.
- **[Prompt](prompt/README.md)**: editor prompt design, tool format and budgets.
- **[Evaluation](evaluation/README.md)**: phases, baselines, reference LoRA and metrics.
- **[Stages](stages/README.md)**: smoke test, pilot, full experiment and ablation.
- **[Repository](repository/README.md)**: flat modular layout, YAML configs, interfaces and the kernel boundary.
- **[Runtime](runtime/README.md)**: Kaggle runs, input paths, output, checkpoint and resume, and the output layout.
- **[Experiments](experiments/README.md)**: hypotheses after the first runs, the result that would refute each one, statistical rules, and phases A to E.
