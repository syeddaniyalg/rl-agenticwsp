# Framework

Proposal Section 5.3 (PDF page 6). The kernel and the agentic framework are built by the project team as a Python-based PyTorch (CUDA) environment.

## Responsibilities of the Framework

- Provide the system prompt that describes the kernel and the task.
- Parse the editor's tool calls.
- Execute them in a sandbox with a step budget $H_{max}$.
- Reset $\theta$ between trajectories.
- Record the log-probabilities of all editor-generated tokens for training.

## Kernel Functions

| Function | Purpose |
|---|---|
| `inspect_model()` | Architecture, layer names, shapes and dtypes of the base model |
| `read_weights(layer_name)` | The requested weight tensor, detached from the computation graph |
| `run_target(prompts)` | Runs the base model on supplied prompts |
| `evaluate_support()` | Cross-entropy loss on the few-shot examples |
| `apply_edit(layer_name, delta_W)` | Validates the shape and adds a tensor update to the selected layer |
| `reset_target()` | Restores the original weights |

## Status

The interface is preliminary. The set of functions and the kind of updates allowed (for example, restricting $\Delta W$ to low-rank updates of selected layers) are design choices to be refined during development.

The formal role of the kernel in the RL problem is in [Environment](../../methodology/environment/README.md).
