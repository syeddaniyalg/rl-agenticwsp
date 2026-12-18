# Stages

## 1. Smoke Test

Checks that the flow works end to end on Kaggle. Ordered from cheapest to most expensive, so a failure stops early.

1. Build one task (data, codes, prompts, first-token check). No GPU.
2. Load θ in fp32 and run a Gated DeltaNet forward pass on T4.
3. Call every kernel function once, including a rank-8 edit through hooks and a reset.
4. Confirm that an autograd call inside a code cell is refused.
5. Compute L_CE(θ) and L_CE(θ*) for a hand-written edit.
6. Load the editor in 4-bit and record memory.
7. Run one full episode with the real editor.
8. Run one group (S = 8) and one GRPO update. Record peak memory and time.

**Reports:** fp32 or fp16 for θ, peak memory per GPU, time per episode and per step, first rewards (for R_c).

## 2. Pilot

A short RL run with the fixed settings and editor LoRA rank 16. It also includes the headroom check and the reference LoRA search.

**Passes when:** the valid-edit rate is clearly above zero, most groups have σ_R > 0, and the meta-test reward rises above the untrained editor. The time per step sets the budget for the full experiment.

## 3. Full Experiment

Full training with the pilot's settings and periodic evaluation, then the final evaluation of the chosen checkpoint.

## 4. Ablation (if time permits)

Editor LoRA rank, for example {4, 16, 64}.
