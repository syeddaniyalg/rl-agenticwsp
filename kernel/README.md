# Kernel

The kernel holds the target model θ, runs the editor's code cells, applies edits, and computes rewards. It follows the [kernel plan](../notes/.notes/plan/kernel/README.md).

## Processes

| Process | Holds | Runs editor code |
|---|---|---|
| Server (`server.py`, trusted) | θ, the edits of every session, the few-shot data, and the held-out data during scoring | No |
| Sandbox, one per session (`worker.py`) | The Python namespace of one trajectory, with the API functions | Yes |
| Client (`client.py`) | Nothing; used by the training and evaluation code | No |

- Each API call in a cell is a request from the sandbox to the server. Results are detached copies.
- Messages from a sandbox are decoded as JSON plus raw tensor bytes, never with pickle, so a cell cannot run code in the server.
- The editor's code never reaches θ, the reward computation, or the held-out data. Held-out data reaches the server only when `score` is called after the episode.
- Autograd is refused inside cells. A cell that runs longer than `cell_timeout` is stopped by restarting its sandbox; the edits are kept.

## API inside a cell

| Function | Returns |
|---|---|
| `inspect_model(full=False)` | Architecture, editable weights and their shapes, edit rank; all parameter names with `full=True` |
| `read_weights(name, rows=None)` | Copy of a weight (with the session's current edit added), optionally some rows |
| `get_activations(prompts, layer, site="output")` | Activations at the last prompt token: the layer output, or the input of the layer's down-projection with `site="mlp_input"` |
| `token_ids(text)` | Token ids of a text |
| `run_target(prompts)` | Greedy answers of the current edited model |
| `evaluate_support()` | Loss and accuracy on the few-shot examples |
| `apply_edit(name, u, v)` | Adds u·vᵀ to a down-projection; u is [out, k], v is [in, k], at most rank 8 in total per weight |
| `reset_target()` | Removes all edits of the session |
| `final_edit()` | Ends the episode |

Prompts are input texts. The kernel wraps each one in the task prompt (instruction, allowed codes, text) with the chat template and thinking off.

## Client methods

| Method | Purpose |
|---|---|
| `start_episode(task, sessions)` | Starts the sandboxes and returns the base model's outputs on the few-shot examples |
| `execute(session, code)` | Runs one cell and returns the observation |
| `score(task)` | Sends the held-out data and returns, per session, the reward, losses, accuracy, validity and edit statistics |
| `end_episode()` | Stops the sandboxes |
| `info()` | The target's description, device, dtype and peak memory, and the cell timeout and output limit |

`start_local_kernel(config)` starts a server on this machine. To host the kernel on another machine, run `python -m kernel.launch` there with the same key in `WSP_KERNEL_KEY` and connect with `kernel.client.connect`.

`kernel.launch` runs offline (`HF_HUB_OFFLINE=1`) and turns off the transformers hub kernels (`USE_HUB_KERNELS=NO`), so the target uses the installed `flash-linear-attention` package and the local model files. Values already set in the environment take precedence.

## Smoke Test

`python scripts/smoke_kernel.py` calls every function once, checks that autograd and invalid edits are refused, checks the timeout, and scores a hand-written edit. It uses the first task in `artifacts/tasks/clinc150_meta_test.jsonl`, or a small built-in task if the file does not exist.
