# Editor

The editor is Qwen3.5-9B (text only) in 4-bit NF4 with LoRA. It follows the [editor plan](../notes/.notes/plan/editor/README.md), with bf16 compute instead of fp16, because the RTX 5060 Ti supports bf16.

## Files

| File | Contents |
|---|---|
| `model.py` | Loading, quantization, LoRA, the input embedding on the CPU, saving the adapter |
| `sampling.py` | Batched sampling with left padding |
| `logprobs.py` | Token log-probabilities of the policy and of the reference policy |

## Loading

- Settings come from the `qwen3.5-9b` entry in `configs/models.yaml`.
- LoRA rank 16 on all linear layers except the output head. `load_editor(..., adapter=path)` resumes from a saved adapter.
- With `offload_embedding: true`, the input embedding table (248,320 × 4096) stays on the CPU. Token ids go to the CPU and the embeddings come back to the GPU, so `generate` and the training forward pass work unchanged.
- Gradient checkpointing is non-reentrant. It is active only in training mode.

## Sampling

- Temperature 1.0 with top-k, top-p and repetition penalties turned off, as in the [training plan](../notes/.notes/plan/training/README.md).
- A turn stops at `<|im_end|>` or at the turn's token limit.
- Rows are left-padded. Padding at the start of a sequence leaves the Gated DeltaNet state unchanged, because the padded inputs are zeroed and the state starts at zero. Padding in the middle of a sequence would change the state, so the KV cache is not kept between turns: every turn reads each full context again.
- Rows are grouped into micro-batches of at most `max_batch_tokens` tokens to bound memory.

## Log-Probabilities

- `token_logprobs(editor, ids)[i]` is log p(ids[i+1] | ids[:i+1]). The action mask of token j therefore lines up with index j − 1.
- The output head is applied in chunks of 512 positions as logit[target] − logsumexp, so the full 8k × 248k logit matrix is never stored.
- With gradients on, saved activations are moved to pinned CPU memory.
- `reference_logprobs` runs the same model with LoRA turned off and without gradients.
