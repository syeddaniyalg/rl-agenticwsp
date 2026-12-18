# Editor

- **Model:** Qwen3.5-9B, text only (vision tower not loaded).
- **Quantization:** 4-bit (bitsandbytes NF4) with LoRA, as a start. Full fine-tuning is not affordable on 2× T4. Weights take about 7.9 GB, because the embedding and output head stay in 16-bit.
- **Compute:** fp16 (T4 has no bf16). LoRA weights in fp32 with loss scaling. Gradient checkpointing.
- **LoRA rank:** 16, on attention, Gated DeltaNet and MLP projections. Fixed for the pilot and the full experiment.
- **Reference policy:** the same model with LoRA turned off.

## Hardware

Kaggle, 2× T4 (16 GB each). All stages, including the smoke test, run there.

| GPU | Use |
|---|---|
| 0 | Editor: generation, forward passes, GRPO update |
| 1 | Kernel: base model, activations, support evaluation, reward |
