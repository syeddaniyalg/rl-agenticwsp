# Repository

A modular, flat layout. Every part (dataset, target model, editor, edit form, training algorithm, evaluation method) is registered under a name and selected in a YAML config, so it can be swapped without code changes.

## Layout

```
rl-agenticwsp/
  kernel/          standalone environment on GPU 1: server, client, api, sandbox, edits, targets/
  data/            sources/ (clinc150, ag_news, trec), task builder
  editor/          editor loading, quantization, LoRA
  agent/           prompt, tool-call parser, episode
  methods/         no_edit, editor, lora_reference
  training/        grpo, rewards, loop
  evaluation/      metrics, evaluator
  common/          seed, registry, config
  configs/         YAML experiment configs
  scripts/         entry points: smoke, pilot, train, evaluate
  notebooks/       thin Kaggle notebooks that run the scripts
  pyproject.toml   lists the top-level packages; installed with pip install -e .
```

## Interfaces

| Interface | Provides | Now |
|---|---|---|
| DataSource | Labeled examples, classes, domains | CLINC150, AG News, TREC |
| TargetAdapter | Layer names, editable weights, activation hooks | Qwen3.5 (Gemma 3 for the final evaluation) |
| EditForm | Validates and applies an edit | Low-rank, r = 8 |
| Method | `edit(task) -> Edit` | No edit, editor, LoRA reference |
| Trainer | Updates the editor from groups of episodes | GRPO |

## Boundary

Only `kernel/` touches the target model. All other packages reach it through `kernel/client.py`.
