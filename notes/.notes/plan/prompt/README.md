# Prompt

## Design

- One tool, `run_python(code)`, in Qwen's native tool-calling format. The kernel functions are available inside the namespace.
- Thinking mode off. Short plain reasoning before each call is allowed.
- The prompt states the goal and the API only, never a strategy. Trained and untrained editors see the same prompt.
- H_max = 12 tool calls. Episode token cap about 8k. On either limit the episode ends with the current edits.
- Observations are cut to 2,000 characters, with a `[step k/12]` header. Tensors print as a summary. Errors show the end of the traceback.

## Template

**System message:** the role (edit weights without gradients), the tool, the API with signatures (see [Kernel](../kernel/README.md)), allowed weights, and the rules (no gradients, at most H_max calls).

**User message (per task):**
```
Target model: {name}, {n_layers} layers, hidden size {d}.

Task: the target model must answer each prompt with the correct code.
Allowed codes: {codes}

Examples (prompt, correct code, current output of the target model):
1. {X_1} | {Y*_1} | {Y_1}
...

The edited model will be tested on new prompts of the same task.
```

**Observation:**
```
[step k/H_max]
{stdout, truncated}
```
