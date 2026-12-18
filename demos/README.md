# Demonstrations

Scripted editing episodes used to warm up the editor before GRPO. The untrained editor never applied an edit in the baseline runs, so every group had the same failure reward and GRPO had nothing to learn from. The demonstrations show it one working method.

## Scripted Policy

Each episode has four tool calls, written in `policy.py`. The code is fixed for a task and a layer and does not depend on the observations.

| Step | What the cell does |
|---|---|
| 1 | Stores the examples, finds the output embedding (`embed_tokens` when the embeddings are tied), reads the first answer token of each code, and prints the support loss and accuracy. |
| 2 | Builds a rank-k edit on one layer. Each column of u is the output embedding of a code's first token minus the mean over the codes, normalized. Each column of v responds to the class-specific part of the down-projection input: the class mean minus the mean over classes, with the common direction projected out, scaled so that the class offset maps to 1. |
| 3 | Tries several scales, relative to the mean norm of the layer output, keeps the one with the lowest support loss, and applies it. |
| 4 | Calls `final_edit()`. |

Every task is run as one group, with one session per layer in `configs/warmup.yaml`. The short sentence before each tool call is drawn from a few fixed wordings.

## Runner

`runner.py` plays the scripted replies through the real kernel with the same `EpisodeRunner.advance` code used for rollouts. The token sequence, the mask, the step headers and the observations are therefore identical in format to real episodes. Only the 9B tokenizer is loaded, not the 9B model.

## Script

`scripts/make_demos.py` runs the policy on tasks from a separate stream (`clinc150_warmup`), so the demonstrations do not share tasks with GRPO. It appends one record per task to `artifacts/warmup/demos.jsonl` and resumes from it. The summary reports the positive-reward share, the accuracy change, and the same numbers per layer.
