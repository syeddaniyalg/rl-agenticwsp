# Models

Proposal Section 5.1 (PDF page 5), and Section 5.5 for the transfer model. The model details below are as stated in the proposal. They have not yet been checked against the model cards.

| Role | Model | Notes from the proposal |
|---|---|---|
| Editor $\phi$ | `Qwen3.5-9B` | Open-weight, Qwen3.5 small series, native tool calling. Used as a text-only agent. Trained with LoRA. Thinking mode is on by default; whether to use it is decided once the framework runs. |
| Base model $\theta$ | `Qwen3.5-0.8B` | Same model edited in the WSP study. Dense, 24 layers, mixing Gated DeltaNet (linear attention) layers with full-attention layers. |
| Scaled base model (if time permits) | `Qwen3.5-2B` or `Qwen3.5-4B` | Optional extension. |
| Transfer base model | Gemma 3 1B | Text-only decoder-only transformer with an architecture different from the hybrid Qwen3.5. Used only for the weight-awareness evaluation, without further training of the editor. |

Collection link given in the proposal: https://huggingface.co/collections/Qwen/qwen35
