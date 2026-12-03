# Kernel

## Execution

- Each action is one Python code cell, run in a persistent namespace.
- The kernel process owns GPU 1 and holds the base model. Editor code reaches the model only through the API, which returns detached copies.
- Errors return as observations and use one step. They do not end the episode.

## Gradient Rule

No autograd and no direct forward-pass access. Any tensor math on what the API returns is allowed.

## API

| Function | Returns |
|---|---|
| `inspect_model()` | Layer names, shapes, dtypes |
| `read_weights(name, rows=None)` | Copy of a weight, optionally some rows |
| `get_activations(prompts, layer)` | Hidden states at the last prompt token |
| `token_ids(text)` | Token ids of a text |
| `run_target(prompts)` | Outputs of the current edited model |
| `evaluate_support()` | Loss and accuracy on the few-shot examples |
| `apply_edit(name, u, v)` | Adds u·vᵀ to the named weight |
| `reset_target()` | Removes all edits |
| `final_edit()` | Ends the episode |

## Edit Form

- Rank r = 8, fixed for the whole experiment. u is [out, 8] and v is [in, 8]. Effective rank may be lower and is reported.
- Allowed weights: MLP down-projections, in any layer. Embedding and output head are excluded.
- Edits are stored as fp32 factors and applied through forward hooks. They are never merged into θ. Reset drops the hooks.

## Precision

- θ in fp32 on GPU 1. If Gated DeltaNet does not run in fp32 on T4, θ switches to fp16, with the edit factors kept in fp32.

## To Confirm in the Smoke Test

- Whether Qwen3.5-0.8B ties its output head to the input embeddings.
- The module names of the down-projections.
