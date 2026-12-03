# Overview

Proposal Sections 1, 2, 6 and 7 (PDF pages 1-2 and 7-8).

## Prior Work (Section 1, page 1)

| Ref | Work | Year | What is generated | Editor |
|---|---|---|---|---|
| [1] | HyperLoRA | 2024 | Low-rank adapters from task information, for few-shot cross-task generalization | Dedicated hypernetwork |
| [2] | Text-to-LoRA | 2025 | Task-specific LoRA adapters from a natural-language task description, in one forward pass | Dedicated hypernetwork |
| [3] | RLEdit | 2025 | Parameter updates for lifelong model editing, cast as RL (hypernetwork is the agent, its update is the action, the edited model's loss is the reward) | Dedicated hypernetwork |
| [4] | Weight-Space Programming (WSP) | 2026 | New weight values written directly, without gradient descent | General-purpose LLM (GPT-6 Astra) |
| [5] | WeightLoop | 2026 | A bounded, reusable parameter-editing program that updates a predictor from experimental feedback | Same frontier LLM, kept fixed |

- **Limitation of [1] to [3].** Each uses a network trained only for weight generation. It has a fixed output form (an adapter or an update) and no general reasoning or programming ability.
- **Key WSP result.** Editing about 0.016% of the weights of Qwen3.5-0.8B raised its MATH-500 accuracy from 7.9% to 48.1%.

## Gap

WSP and WeightLoop rely on a frontier model as the editor. Its ability to edit weights plausibly comes from its scale. It was not trained for weight editing, and the ability was not shown to be learnable. The project asks whether a small open-weight agentic model (Qwen) can be *trained* to do it, and how far the ability extends.

## Research Question (Section 2, pages 1-2)

> Can a small, open-weight agentic language model be trained, through reinforcement learning from the measured effect of its own parameter edits, to perform weight-space programming on another language model, and how far does this learned capability extend?

In concrete terms, a small agentic LLM (the editor) inspects a target model's parameters through a Python kernel and writes executable programs that change them. The editor is trained with the held-out improvement of its edits as the reward.

## Sub-questions

| # | Name | Question | Evaluated by |
|---|---|---|---|
| 1 | Learnability | Does RL improve the editor's edits (lower held-out loss) compared with the same editor before training? | Unseen CLINC150 tasks, see [Training and Evaluation](../experiments/training-evaluation/README.md) |
| 2 | Task generalization | Does the editor learn a reusable policy that transfers to held-out tasks, or does it memorize edits? | AG News and TREC tasks |
| 3 | Weight-awareness | Does the editor understand weight-space semantics well enough to edit a different model family? | Gemma 3 1B on held-out CLINC150 tasks |

## Limitations (Section 6, page 7)

- No differentiable path exists through $\partial \Delta W / \partial \tau$, the map from generated tokens to the executed weight update. Training therefore uses a policy gradient.
- The reward is sparse. It arrives only after a full trajectory and does not say which tokens caused the result.
- Whether this signal is informative enough is an empirical hypothesis that the experiments test directly.
- The study is exploratory. Positive and negative results are both meaningful. A negative result would be analyzed in terms of reward quality, action space and generalization.

## Conclusion (Section 7, pages 7-8)

The editor inspects and edits a base model's weights through a Python kernel and is trained with GRPO, using the held-out cross-entropy improvement of its own edits as the reward. It is evaluated on unseen tasks, out-of-domain tasks and a different model family. The outcome depends on whether the reward is an informative training signal.

## References (page 8)

[1] HyperLoRA (Findings of EMNLP 2024). [2] Text-to-LoRA (ICML 2025). [3] RLEdit, "Reinforced Lifelong Editing for Language Models" (ICML 2025). [4] Sparks of Weight-Space Programming (MIT CSAIL technical report, November 2026). [5] WeightLoop (arXiv:2611.07319, 2026). [6] CLINC150 (EMNLP-IJCNLP 2019). [7] AG News, character-level CNNs (NIPS 2015). [8] TREC, learning question classifiers (COLING 2002). [9] Gemma 3 Technical Report (2025).
