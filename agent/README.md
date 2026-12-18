# Agent

The agent runs episodes: the editor writes code cells, the kernel runs them, and the observations go back to the editor. It follows the [prompt plan](../notes/.notes/plan/prompt/README.md).

## Files

| File | Contents |
|---|---|
| `prompt.py` | The tool definition, the system message and the user message |
| `parser.py` | Reads the tool call from a reply |
| `transcript.py` | The token transcript of one episode and its action mask |
| `episode.py` | Runs a group of episodes on one task |

## Prompt

- One tool, `run_python(code)`, in Qwen's native tool-calling format, with thinking off.
- The system message gives the role, the tool, the kernel functions with their signatures, the allowed weights, the rank limit and the rules. It gives no strategy.
- The user message follows the template in the plan, with one change: each example is written as labeled fields (prompt, correct code, the base model's answer, and whether that answer is right), followed by the number of examples the base model gets right. The untrained editor misread the plan's unlabeled `prompt | code | output` lines as already correct.

## Transcript

- An episode is one token sequence, built step by step and never re-rendered from text. It matches the chat template exactly.
- The mask is 1 on every sampled token, including the sampled `<|im_end|>`, and 0 on the prompt, the observations, and any token added by the agent.
- An observation is `[step k/12]` followed by the kernel output (at most 2,000 characters). Its text is tokenized with special tokens split, so printed text such as `<|im_start|>` cannot act as a control token.

## Episode Rules

| Event | Result |
|---|---|
| A reply with a valid tool call | The code runs in the kernel; this uses one step |
| A reply with a broken tool call | An error observation; this uses one step |
| A reply with several tool calls | Only the first runs, and the observation says so |
| A reply without a tool call | The episode ends |
| `final_edit()` | The episode ends |
| 12 steps | The episode ends |
| The 8k token cap, or less than `min_turn_tokens` left | The episode ends |
| A turn longer than `turn_tokens` | It is cut and closed with `<|im_end|>` (mask 0) |

In every case the edits in place at the end are scored. `EpisodeRunner.run_group` returns the trajectories and the raw kernel scores. Clipping the reward belongs to training.

## Smoke Test

`python scripts/smoke_episode.py` starts the kernel, loads the editor, checks the LoRA targets, checks that a left-padded row gives the same greedy tokens and distributions as the row alone over 16 decode steps, runs one group, and saves the transcripts to `artifacts/smoke/episode.json`.
- `--sessions 8` runs a full group.
- `--backward` adds one backward pass on the longest episode and reports its memory and time.
