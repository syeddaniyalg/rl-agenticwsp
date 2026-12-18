# Session Handoff

Summary of a planning session held on the Mac on 2026-12-02, written so that a new session on the PC can continue without the earlier conversation. Read `notes/.claude/CLAUDE.md` and `notes/.notes/NOTES.md` first, then this file.

## Purpose of the Move

The project folder is moved from the MacBook to a Windows or Linux PC with an NVIDIA RTX 5060 Ti (16 GB). The goal is to run the smoke test and, if memory allows, the training locally instead of on Kaggle, so that results can be tracked directly. Kaggle (2× T4) remains the fallback.

## Project State

- **Built:** dataset download (CLINC150, AG News, TREC), model download, task construction with random codes, and the domain-based CLINC150 split. Files: `data/`, `models/`, `common/`, `scripts/`, `configs/`.
- **Not built:** `kernel/`, `editor/`, `agent/`, `methods/`, `training/`, `evaluation/`, the smoke, pilot, train and evaluate scripts, and the notebooks. See `notes/.notes/plan/repository/README.md`.
- **Not verified:** none of the existing code was run during the session.
- **Repository:** the `notes/` folder is not committed. The root `README.md` is empty.

## Hardware Analysis

### RTX 5060 Ti, 16 GB (PC)

The plan assumes two 16 GB GPUs, one for the editor and one for the base model. On a single 16 GB GPU both must fit together. Approximate budget:

| Item | Approximate memory |
|---|---|
| Editor, Qwen3.5-9B in NF4 (from the plan) | 7.9 GB |
| Editor LoRA (rank 16) with optimizer states | 1 GB |
| Base model, Qwen3.5-0.8B in fp32 | 3.2 GB |
| Base model in bf16 instead | 1.6 GB |
| Training activations for episodes up to 8k tokens | 2 to 4 GB |
| CUDA overhead | 0.5 to 1 GB |
| **Total** | **14 to 17 GB** |

Conclusion: possible but tight. It is not confirmed until measured on the card.

Adjustments that make it realistic. These depart from the agreed plan and must be discussed with the group before adoption.

1. Run the base model in bf16 instead of fp32. The 5060 Ti supports bf16, unlike the T4. Edit factors stay in fp32.
2. Compute the GRPO update one trajectory at a time.
3. Compute token log-probabilities in chunks. The editor vocabulary has 248,320 tokens, so full logits for an 8k-token episode take 4 to 8 GB.
4. Lower the episode token cap below 8k if memory is still short.

Risks to check first:

- **PyTorch:** the card (Blackwell, sm_120) requires PyTorch 2.7 or newer built with CUDA 12.8 or newer.
- **bitsandbytes:** no official confirmation of NF4 support on sm_120 was found. One user report describes corrupted output on a 5060 Ti, and another describes slow NF4 on Blackwell. Editor output in NF4 must be checked against a 16-bit reference before relying on it.
- **Speed:** a single GPU runs generation, the kernel and the update in turn. Time per step is unknown until measured.
- **Windows:** WSL2 is the safer environment for this stack.

### Mac Mini, 24 GB (not suitable for training)

- Official bitsandbytes support for Apple Silicon is listed as planned, not shipped. Without 4-bit, the editor alone needs about 18 GB.
- The fast Gated DeltaNet kernels (flash-linear-attention, causal-conv1d) require CUDA. On MPS, transformers falls back to a much slower path, which affects both models.
- The GPU is far slower for this workload.
- MLX could run the models, but it would require a second implementation of the editor and training code.

The Mac remains useful for writing and debugging code: data and task code, the kernel with the 0.8B base model, and the episode logic with a small stand-in editor.

## Agreed Workflow

- Develop on the Mac or over VS Code Remote SSH to the PC (through Tailscale).
- Run the smoke test and training on the PC if the memory check passes.
- Use Kaggle if it does not.

## Next Step

Write a memory and compatibility check script for the PC, matching smoke test steps 2, 6 and 8 in `notes/.notes/plan/stages/README.md`:

1. Confirm that PyTorch detects the GPU and supports sm_120.
2. Load the editor in NF4 and confirm that its output is coherent.
3. Load the base model in bf16 on the same GPU.
4. Report peak memory, and optionally the memory of one forward and backward pass on a long sequence.

## Sources Consulted

- Qwen3.5-9B configuration: https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json
- PyTorch sm_120 support: https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099
- bitsandbytes on Blackwell: https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1851
- bitsandbytes report on a 5060 Ti: https://discuss.vllm.ai/t/field-report-awq-on-rtx-5060-ti-sm-120-blackwell-awq-marlin-triton-attn-working/2463
- bitsandbytes backend status: https://huggingface.co/docs/bitsandbytes/main/installation
- Gated DeltaNet on MPS: https://github.yezi957.workers.dev/mpsops/mps-linear-attention
