# Result History

A dated record of every result, newest first. New results are added at the top and older entries are never changed, so the history of the project stays visible. The source file of each number is given in brackets.

## Summary Table

| Date | Stage | Editor | Tasks | Episodes | Valid edits | Accuracy change | Mean reward |
|---|---|---|---|---|---|---|---|
| 2026-12-27 | Phase H2, locality on Gemma 3 1B, edit × 0.25 | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.25 | 50 test | 50 | 100% | +0.17 | n/a |
| 2026-12-27 | Phase H2, locality on Gemma 3 1B, edit × 0.75 | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.75 | 50 test | 50 | 100% | +0.38 | n/a |
| 2026-12-27 | Phase H2, locality on CLINC150, edit × 0.25 | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.25 | 50 test | 50 | 100% | +0.26 | n/a |
| 2026-12-27 | Phase H2, locality on CLINC150, edit × 0.75 | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.75 | 50 test | 50 | 100% | +0.46 | n/a |
| 2026-12-27 | Phase I, CLINC150 | GRPO, `down_proj` scale, accuracy reward | 50 test | 200 | 94.0% | +0.42 | n/a |
| 2026-12-27 | Phase I, GRPO training, 60 steps | Warm-up, then GRPO with accuracy reward, `down_proj` scale | 120 meta-train | 960 | 97.3% | +0.46 | 0.42 (accuracy, clipped) |
| 2026-12-27 | Phase H, locality on Gemma 3 1B, edit halved | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.5 | 50 test | 50 | 100% | +0.31 | n/a |
| 2026-12-27 | Phase H, locality on CLINC150, edit halved | GRPO, `down_proj` scale, own 4 episodes, replayed, edit multiplied by 0.5 | 50 test | 50 | 100% | +0.40 | n/a |
| 2026-12-26 | Phase G, edit-size sweep, CLINC150 | Scripted recipe, `down_proj` scale, factor 4.0, selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.02 | n/a |
| 2026-12-26 | Phase G, edit-size sweep, CLINC150 | Scripted recipe, `down_proj` scale, factor 2.0, selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.39 | n/a |
| 2026-12-26 | Phase G, edit-size sweep, CLINC150 | Scripted recipe, `down_proj` scale, factor 1.0, selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.50 | n/a |
| 2026-12-26 | Phase G, edit-size sweep, CLINC150 | Scripted recipe, `down_proj` scale, factor 0.5, selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.45 | n/a |
| 2026-12-26 | Phase G, edit-size sweep, CLINC150 | Scripted recipe, `down_proj` scale, factor 0.25, selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.33 | n/a |
| 2026-12-26 | Phase F, AG News | Warm-up, `down_proj` scale | 50 test | 200 | 76.0% | +0.06 | n/a |
| 2026-12-26 | Phase F, AG News | GRPO, `down_proj` scale | 50 test | 200 | 79.5% | +0.08 | n/a |
| 2026-12-26 | Phase D, locality on Gemma 3 1B, seed 44 | GRPO, `down_proj` scale, seed 44, own 4 episodes, replayed | 47 test | 47 | 100% | +0.38 | n/a |
| 2026-12-26 | Phase F, TREC | Warm-up, `down_proj` scale | 50 test | 200 | 81.5% | +0.17 | n/a |
| 2026-12-26 | Phase F, TREC | GRPO, `down_proj` scale | 50 test | 200 | 77.5% | +0.17 | n/a |
| 2026-12-25 | Phase C, Gemma 3 1B baselines | Few-shot LoRA reference, 26 layers (no editor) | 50 test | 50 | 100% | +0.53 | n/a |
| 2026-12-25 | Phase C, Gemma 3 1B baselines | In-context learning (no editor) | 50 test | 50 | n/a | +0.51 | n/a |
| 2026-12-25 | Phase C, Gemma 3 1B baselines | Scripted recipe, `down_proj` scale, selected from 8 layers (no editor) | 50 test | 400 | 100% | +0.44 | n/a |
| 2026-12-25 | Phase D, locality on Gemma 3 1B, seed 43 | GRPO, `down_proj` scale, seed 43, own 4 episodes, replayed | 48 test | 48 | 100% | +0.37 | n/a |
| 2026-12-25 | Phase D, locality on CLINC150, seed 44 | GRPO, `down_proj` scale, seed 44, own 4 episodes, replayed | 50 test | 50 | 100% | +0.51 | n/a |
| 2026-12-24 | Phase D, locality on CLINC150, seed 43 | GRPO, `down_proj` scale, seed 43, own 4 episodes, replayed | 50 test | 50 | 100% | +0.49 | n/a |
| 2026-12-24 | Phase C, Gemma 3 1B, equal budget | Scripted recipe, `down_proj` scale, selected from 4 layers (no editor) | 50 test | 200 | 100% | +0.43 | n/a |
| 2026-12-24 | Phase E2, CLINC150 | GRPO, `down_proj` scale, 120 steps | 50 test | 200 | 95.0% | +0.43 | n/a |
| 2026-12-24 | Phase E2, GRPO training, steps 61 to 120 | GRPO, `down_proj` scale, continued from step 60 | 120 meta-train | 960 | 96.5% | +0.45 | 0.57 (clipped) |
| 2026-12-24 | Phase E, Gemma 3 1B, seed 44 | Warm-up, `down_proj` scale | 50 test | 200 | 92.5% | +0.31 | n/a |
| 2026-12-24 | Phase E, Gemma 3 1B, seed 44 | GRPO, `down_proj` scale | 50 test | 200 | 97.0% | +0.32 | n/a |
| 2026-12-24 | Phase E, Gemma 3 1B, seed 43 | Warm-up, `down_proj` scale | 50 test | 200 | 93.0% | +0.30 | n/a |
| 2026-12-24 | Phase E, Gemma 3 1B, seed 43 | GRPO, `down_proj` scale | 50 test | 200 | 97.5% | +0.33 | n/a |
| 2026-12-24 | Phase E, CLINC150, seed 44 | Warm-up, `down_proj` scale | 50 test | 200 | 92.5% | +0.40 | n/a |
| 2026-12-24 | Phase E, CLINC150, seed 44 | GRPO, `down_proj` scale | 50 test | 200 | 95.5% | +0.43 | n/a |
| 2026-12-24 | Phase E, GRPO training, seed 44, 60 steps | Warm-up, then GRPO, `down_proj` scale | 120 meta-train | 960 | 96.0% | +0.46 | 0.49 (clipped) |
| 2026-12-24 | Phase E, CLINC150, seed 43 | Warm-up, `down_proj` scale | 50 test | 200 | 89.5% | +0.38 | n/a |
| 2026-12-24 | Phase E, CLINC150, seed 43 | GRPO, `down_proj` scale | 50 test | 200 | 97.0% | +0.42 | n/a |
| 2026-12-24 | Phase E, GRPO training, seed 43, 60 steps | Warm-up, then GRPO, `down_proj` scale | 120 meta-train | 960 | 96.6% | +0.47 | 0.50 (clipped) |
| 2026-12-23 | Phase D, locality on Gemma 3 1B | GRPO, `down_proj` scale, own 4 episodes, replayed | 48 test | 48 | 100% | +0.41 | n/a |
| 2026-12-21 | Phase D, locality on CLINC150 | GRPO, `down_proj` scale, own 4 episodes, replayed | 50 test | 50 | 100% | +0.49 | n/a |
| 2026-12-20 | Phase C, Gemma 3 1B transfer | GRPO, `down_proj` scale | 50 test | 200 | 95.0% | +0.33 | n/a |
| 2026-12-20 | Phase C, CLINC150 | GRPO, `down_proj` scale | 50 test | 200 | 96.5% | +0.43 | n/a |
| 2026-12-20 | Phase C, GRPO training, 60 steps | Warm-up, then GRPO, `down_proj` scale | 120 meta-train | 960 | 97.9% | +0.46 | 0.52 (clipped) |
| 2026-12-19 | Phase C, supervised warm-up | Trained on 398 demonstrations, `down_proj` scale | 200 | n/a | n/a | n/a | n/a |
| 2026-12-19 | Phase C, scripted demonstrations | Hand-written policy, `down_proj` scale | 200 meta-train | 1,600 | 100% | +0.43 | n/a |
| 2026-12-19 | Phase B, AG News | GRPO | 50 test | 200 | 94.0% | +0.05 | n/a |
| 2026-12-19 | Phase B, TREC | GRPO | 50 test | 200 | 93.0% | +0.21 | n/a |
| 2026-12-19 | Phase B, CLINC150 | GRPO | 50 test | 200 | 97.5% | +0.42 | n/a |
| 2026-12-19 | Phase B, CLINC150 | Scripted recipe, layer selected from 14, 16, 18, 20 (no editor) | 50 test | 50 | 100% | +0.49 | n/a |
| 2026-12-18 | Phase C, Gemma 3 1B | Scripted recipe, `down_proj` scale, random layer (no editor) | 20 meta-test | 160 | 100% | +0.34 | n/a |
| 2026-12-15 | Phase A, CLINC150 | Untrained | 20 meta-test | 80 | 2.5% | −0.00 | n/a |
| 2026-12-15 | Phase A, CLINC150 | Scripted recipe, support-selected layer (no editor) | 20 meta-test | 20 | 100% | +0.48 | n/a |
| 2026-12-15 | Phase A, CLINC150 | In-context learning (no editor) | 20 meta-test | 20 | n/a | +0.50 | n/a |
| 2026-12-15 | Phase A, CLINC150 | Layer-18 LoRA reference (no editor) | 20 meta-test | 20 | 100% | +0.50 | n/a |
| 2026-12-14 | AG News generalization | Few-shot LoRA reference (no editor) | 20 test | 20 | 100% | +0.11 | −2.90 |
| 2026-12-14 | AG News generalization | GRPO | 20 test | 80 | 95.0% | +0.05 | −0.36 |
| 2026-12-12 | AG News generalization | Warm-up | 20 test | 80 | 65.0% | +0.04 | −0.37 |
| 2026-12-12 | TREC generalization | Few-shot LoRA reference (no editor) | 20 test | 20 | 100% | +0.20 | −2.27 |
| 2026-12-12 | TREC generalization | GRPO | 20 test | 80 | 92.5% | +0.20 | 0.24 |
| 2026-12-12 | TREC generalization | Warm-up | 20 test | 80 | 78.8% | +0.17 | 0.21 |
| 2026-12-10 | Gemma 3 1B transfer | Few-shot LoRA reference (no editor) | 20 meta-test | 20 | 100% | +0.53 | 5.71 |
| 2026-12-10 | Gemma 3 1B transfer | GRPO | 20 meta-test | 80 | 95.0% | −0.07 | −3.05 |
| 2026-12-10 | Gemma 3 1B transfer | Warm-up | 20 meta-test | 80 | 96.3% | −0.09 | −3.66 |
| 2026-12-09 | Meta-test evaluation | Few-shot LoRA reference (no editor) | 20 meta-test | 20 | 100% | +0.44 | −0.37 |
| 2026-12-09 | Meta-test evaluation | GRPO | 20 meta-test | 80 | 98.8% | +0.37 | 0.21 |
| 2026-12-09 | Meta-test evaluation | Warm-up | 20 meta-test | 80 | 90.0% | +0.37 | 0.44 |
| 2026-12-06 | GRPO training, 60 steps | Warm-up, then GRPO | 120 meta-train | 960 | 98.8% | +0.45 (valid edits) | 0.45 (clipped) |
| 2026-12-05 | Warm-up check | After warm-up | 1 meta-train | 8 | 100% | +0.39 | 0.03 |
| 2026-12-05 | Supervised warm-up | Trained on 396 demonstrations | 200 | n/a | n/a | n/a | n/a |
| 2026-12-05 | Scripted demonstrations | Hand-written policy | 200 meta-train | 1,600 | 100% | +0.40 | n/a |
| 2026-12-05 | Untrained editor check | Untrained | 1 meta-train | 8 | 0% | 0 | n/a |
| 2026-12-05 | Untrained editor baseline | Untrained | 1 meta-train | 8 | 0% | 0 | n/a |

Accuracy change is the accuracy of the edited target on the held-out examples minus the accuracy of the unedited target, on a scale from 0 to 1.

## 2026-12-27: Phase H2, the Gemma Editor's Edits at Several Sizes [analysis/phase_h2_gemma_shrinks.json, analysis/phase_h2_gemma_shrinks_vs_lora.json, evaluation/phase_h/gemma_grpo_down_proj_shrink*]

- **Question (H6).** Does the size trade-off found on Qwen3.5-0.8B hold on Gemma 3 1B, and at which size is the Gemma editor as local as LoRA?
- **Method.**
  - The same as the Qwen Phase H2 entry. The replayed edits of the Gemma GRPO editor (Phase C, seed 42) were multiplied by 0.75 and by 0.25 (`configs/locality_gemma.yaml`, `scripts/run_phase_h2_gemma.ps1`).
  - These two runs were combined with the full-size edits (Phase D) and the half-size edits (Phase H) on the 50 `clinc150_test` tasks.
  - Two comparisons were made. The first uses the full-size edit as the reference, on all 50 tasks. The second uses LoRA on all 26 layers as the reference, on the 48 tasks shared with LoRA (the same 2 tasks as in the earlier Gemma locality entries are left out).
  - Run on the PC. No step failed.
- **Replay check.** All 100 new edits matched their saved loss and were valid. The mean edit size was 0.13 at 0.75 and 0.04 at 0.25, against 0.18 for the full edit.
- **Results.** ± is a 95% normal interval over the 50 tasks.

| Method | Edit size | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|---|---|
| Full edit | 0.18 | +0.402 ± 0.045 | +0.215 ± 0.083 | −0.077 ± 0.012 | +2.53 ± 0.81 |
| Edit × 0.75 | 0.13 | +0.378 ± 0.041 | +0.126 ± 0.058 | −0.056 ± 0.012 | +1.62 ± 0.62 |
| Edit × 0.5 | 0.09 | +0.307 ± 0.045 | +0.056 ± 0.033 | −0.034 ± 0.011 | +0.80 ± 0.39 |
| Edit × 0.25 | 0.04 | +0.174 ± 0.041 | +0.015 ± 0.014 | −0.012 ± 0.007 | +0.21 ± 0.18 |

On the 48 tasks shared with LoRA, LoRA on all 26 layers gave +0.548 ± 0.033, −0.016 ± 0.008, −0.045 ± 0.009 and −1.74 ± 0.31, in the same column order.

- **Paired differences, method minus the full-size edit.**
  - Paired bootstrap with 10,000 resamples and Holm correction over the 9 comparisons (3 sizes, 3 locality measures). Brackets give the 95% bootstrap interval.
  - A negative value for the two loss measures and a positive value for unrelated-task accuracy mean less harm than the full-size edit.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| Edit × 0.75 | −0.089 [−0.121, −0.061], Holm p 0.002 | +0.021 [+0.017, +0.025], Holm p 0.002 | −0.911 [−1.140, −0.699], Holm p 0.002 |
| Edit × 0.5 | −0.159 [−0.221, −0.106], Holm p 0.002 | +0.043 [+0.036, +0.051], Holm p 0.002 | −1.734 [−2.256, −1.287], Holm p 0.002 |
| Edit × 0.25 | −0.200 [−0.283, −0.131], Holm p 0.002 | +0.064 [+0.054, +0.075], Holm p 0.002 | −2.322 [−3.111, −1.642], Holm p 0.002 |

- **Paired differences, method minus LoRA on all 26 layers, 48 tasks.** Holm correction over the 12 comparisons (4 methods, 3 locality measures). A positive value for the two loss measures and a negative value for unrelated-task accuracy mean more harm than LoRA.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| Full edit | +0.231 [+0.154, +0.325], Holm p 0.002 | −0.030 [−0.045, −0.015], Holm p 0.002 | +4.180 [+3.361, +5.107], Holm p 0.002 |
| Edit × 0.75 | +0.144 [+0.090, +0.209], Holm p 0.002 | −0.010 [−0.026, +0.005], Holm p 0.32 | +3.320 [+2.641, +4.087], Holm p 0.002 |
| Edit × 0.5 | +0.074 [+0.043, +0.110], Holm p 0.002 | +0.011 [−0.005, +0.026], Holm p 0.32 | +2.535 [+2.039, +3.067], Holm p 0.002 |
| Edit × 0.25 | +0.032 [+0.017, +0.050], Holm p 0.002 | +0.032 [+0.020, +0.043], Holm p 0.002 | +1.952 [+1.600, +2.292], Holm p 0.002 |

- **Reading.**
  - **The trade-off holds on Gemma.** Every smaller size causes significantly less harm than the full-size edit on all three measures. The on-task gain falls from +0.402 to +0.378, +0.307 and +0.174.
  - **Factor 0.75 is again the cheapest reduction.** It keeps 94% of the gain and removes about a third of the harm on each measure. The gain falls faster at small sizes than on Qwen: at 0.25 it keeps 43% of the gain, against 54% on Qwen.
  - **Against LoRA, Gemma differs from Qwen.**
    - At every size, LoRA causes less harm on general text and on unrelated-task loss. On Gemma, LoRA lowers the unrelated-task loss (−1.74), while every editor size raises it.
    - On unrelated-task accuracy, the editor is worse than LoRA at full size, level at 0.75 and 0.5, and better at 0.25.
    - On Qwen, by contrast, the editor at 0.25 was more local than LoRA on layer 18 on all three measures.
  - **H6.** On Gemma, shrinking makes the editor's edits much more local, but it does not make them as local as LoRA on two of the three measures. LoRA also has the larger on-task gain (+0.548 against +0.174 at 0.25).
- **Limits.**
  - The on-task accuracy differences were not tested in pairs.
  - The Gemma comparison uses LoRA on all 26 layers, because no layer-18 LoRA was run on Gemma. The Qwen comparison used layer-18 LoRA, so the two targets are not compared against the same LoRA variant.
  - The limits of the earlier locality entries apply.

## 2026-12-27: Phase H2, the Editor's Edits at Several Sizes [analysis/phase_h2_shrinks.json, analysis/phase_h2_shrinks_vs_lora.json, evaluation/phase_h/clinc_grpo_down_proj_shrink*]

- **Question (H6).** Phase H measured the editor's edits at half size. How do the gain and the harm change across more sizes, and at which size is the editor as local as LoRA?
- **Method.** The same as the Qwen Phase H entry, with the replayed edits multiplied by 0.75 and by 0.25 (`scripts/run_phase_h2.ps1`). These two runs were combined with the full-size edits (Phase D) and the half-size edits (Phase H) on the same 50 `clinc150_test` tasks. Two comparisons were made: one with the full-size edit as the reference, and one with LoRA on layer 18 as the reference, so that each edit size is tested against LoRA. Run on the PC.
- **Replay check.** All 100 new edits matched their saved loss and were valid.
- **Results.** ± is a 95% normal interval over the 50 tasks.

| Method | Edit size | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|---|---|
| Full edit | 0.40 | +0.488 ± 0.036 | +0.181 ± 0.074 | −0.076 ± 0.012 | +0.82 ± 0.31 |
| Edit × 0.75 | 0.30 | +0.464 ± 0.039 | +0.093 ± 0.035 | −0.048 ± 0.011 | +0.42 ± 0.19 |
| Edit × 0.5 | 0.20 | +0.399 ± 0.045 | +0.038 ± 0.013 | −0.020 ± 0.008 | +0.16 ± 0.08 |
| Edit × 0.25 | 0.10 | +0.263 ± 0.047 | +0.009 ± 0.003 | −0.003 ± 0.002 | +0.03 ± 0.02 |
| LoRA, layer 18 | 0.088 | +0.514 ± 0.031 | +0.028 ± 0.003 | −0.018 ± 0.006 | +2.40 ± 0.24 |
| LoRA, 24 layers | 0.010 | +0.496 ± 0.035 | +0.009 ± 0.002 | −0.024 ± 0.005 | +3.73 ± 0.29 |

- **Paired differences, method minus the full-size edit.** Paired bootstrap with 10,000 resamples and Holm correction over the 9 comparisons (3 sizes, 3 locality measures). Brackets give the 95% bootstrap interval. A negative value for the two loss measures and a positive value for unrelated-task accuracy mean less harm than the full-size edit.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| Edit × 0.75 | −0.088 [−0.132, −0.055], Holm p 0.002 | +0.028 [+0.023, +0.034], Holm p 0.002 | −0.398 [−0.541, −0.281], Holm p 0.002 |
| Edit × 0.5 | −0.143 [−0.211, −0.091], Holm p 0.002 | +0.056 [+0.047, +0.064], Holm p 0.002 | −0.661 [−0.912, −0.459], Holm p 0.002 |
| Edit × 0.25 | −0.172 [−0.251, −0.109], Holm p 0.002 | +0.073 [+0.062, +0.085], Holm p 0.002 | −0.791 [−1.107, −0.540], Holm p 0.002 |

- **Paired differences, method minus LoRA on layer 18.** Holm correction over the 15 comparisons (5 methods, 3 locality measures). A negative value for the two loss measures and a positive value for unrelated-task accuracy mean less harm than LoRA on layer 18.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| Full edit | +0.153 [+0.089, +0.233], Holm p 0.003 | −0.058 [−0.070, −0.045], Holm p 0.003 | −1.581 [−1.981, −1.115], Holm p 0.003 |
| Edit × 0.75 | +0.064 [+0.034, +0.102], Holm p 0.003 | −0.029 [−0.041, −0.018], Holm p 0.003 | −1.980 [−2.294, −1.639], Holm p 0.003 |
| Edit × 0.5 | +0.009 [−0.002, +0.023], Holm p 0.26 | −0.002 [−0.011, +0.006], Holm p 0.63 | −2.242 [−2.497, −1.980], Holm p 0.003 |
| Edit × 0.25 | −0.019 [−0.023, −0.016], Holm p 0.003 | +0.015 [+0.010, +0.021], Holm p 0.003 | −2.372 [−2.614, −2.135], Holm p 0.003 |
| LoRA, 24 layers | −0.019 [−0.022, −0.015], Holm p 0.003 | −0.006 [−0.012, +0.001], Holm p 0.25 | +1.325 [+1.042, +1.608], Holm p 0.003 |

- **Reading.**
  - **The gain and the harm fall together as the edit shrinks.** Every smaller size causes significantly less harm than the full-size edit on all three measures. The on-task gain falls from +0.488 to +0.464, +0.399, and +0.263.
  - **Factor 0.75 is the cheapest reduction.** It keeps 95% of the gain and about halves the harm on all three measures.
  - **Against LoRA on layer 18.** At full size and at 0.75, the editor causes more harm on general text and unrelated-task accuracy and less on unrelated-task loss. At 0.5 it is level on the first two and better on the third. At 0.25 it causes significantly less harm than LoRA on all three measures.
  - **H6.** The editor can be made as local as LoRA, or more local, by shrinking its edit. The price is on-task accuracy: at 0.25 the gain is about half of the gain of LoRA (+0.263 against +0.514).
- **Limits.** The on-task accuracy differences were not tested in pairs. Only Qwen3.5-0.8B was measured at these sizes; the Gemma runs (`scripts/run_phase_h2_gemma_mac.sh`) have not been made. The limits of the earlier locality entries apply.

## 2026-12-27: Phase I, GRPO With an Accuracy Reward [analysis/phase_i_accuracy_reward.json, evaluation/phase_i/, runs/grpo_accuracy/]

- **Question (H3).** Does GRPO help more if each episode is rewarded by its accuracy gain rather than by the drop in loss?
- **Method.** GRPO was trained again from the same warm-up adapter as in Phase C, with every setting unchanged except the reward (`configs/grpo_accuracy.yaml`, `scripts/run_phase_i.ps1`). Each valid episode was rewarded by its held-out accuracy minus the accuracy of the unedited target; an invalid episode received −1. The reward was clipped to [−1, 1]. The new option `reward` in `training/grpo.py` selects the reward; the default remains the loss reward. Seed 42, 60 steps. The editor was then tested on the 50 `clinc150_test` tasks with 4 episodes each and compared with the Phase C editors. Run on the PC.
- **Training.** Training failed three times and finished on the fourth attempt; each attempt resumed from the last saved step. Over the 60 steps, the mean training reward was 0.42, 97.3% of the edits were valid, and the mean accuracy change was +0.46, the same as with the loss reward in Phase C (+0.46). Only 2 of the 120 groups had no spread in reward and were skipped, so the coarse accuracy reward did not stop learning. The test run failed once and resumed.
- **Results.** ± is a 95% normal interval over the 50 tasks. Differences are paired bootstrap with Holm correction over the 5 comparisons.

| Method | Valid edits | Accuracy change | Best episode per task, chosen on held-out data | Difference from accuracy-reward GRPO |
|---|---|---|---|---|
| GRPO, accuracy reward | 94.0% | +0.421 ± 0.037 | +0.513 ± 0.034 | reference |
| GRPO, loss reward (Phase C) | 96.5% | +0.434 ± 0.038 | +0.515 ± 0.035 | +0.012 [−0.013, +0.038], Holm p 0.68 |
| Warm-up (Phase C) | 96.0% | +0.414 ± 0.034 | +0.527 ± 0.034 | −0.007 [−0.043, +0.028], Holm p 0.71 |
| GRPO, accuracy reward, best of 4 | 100.0% | +0.493 ± 0.037 | n/a | +0.072 [+0.047, +0.097], Holm p 0.001 |
| GRPO, loss reward, best of 4 | 100.0% | +0.488 ± 0.036 | n/a | +0.067 [+0.043, +0.092], Holm p 0.001 |
| Warm-up, best of 4 | 100.0% | +0.488 ± 0.035 | n/a | +0.067 [+0.025, +0.106], Holm p 0.006 |

- **Reading.**
  - **H3 is not supported.** The accuracy-reward editor does not differ significantly from the loss-reward editor or from the warm-up editor on single episodes. After selection by support score, the three editors differ by at most 0.005; these pairs were not tested.
  - **The choice of reward does not explain the small effect of GRPO.** With either reward, GRPO ends close to the warm-up editor, which agrees with the Phase E and E2 entries.
  - The accuracy-reward editor has a slightly lower share of valid edits (94.0% against 96.5%); this difference was not tested.
- **Limits.** One seed and 60 steps. The best-of-4 editors were not compared with each other directly; their means differ by at most 0.005.

## 2026-12-27: Phase H, the Gemma Editor's Edits at Half Size [analysis/phase_h_gemma_locality.json, evaluation/phase_h/gemma_grpo_down_proj_half*]

- **Question (H6).** Does halving the editor's chosen edit reduce the harm on Gemma 3 1B as it did on Qwen3.5-0.8B, and is the Gemma editor then as local as LoRA?
- **Method.** The same as the Qwen Phase H entry below, applied to the support-selected episodes of the Gemma GRPO editor (Phase C, seed 42) on the 50 `clinc150_test` tasks (`configs/locality_gemma.yaml`, `scripts/run_phase_h_gemma_mac.sh`). The half-size editor is the reference; the full-size editor and LoRA are the Phase D results on the same tasks. Run on the Mac.
- **Replay check.** All 50 edits matched their saved loss and were valid. The comparison uses the 48 tasks shared by all methods, since the same 2 tasks as in the earlier Gemma locality entries are left out for LoRA. On these tasks the mean edit size fell from 0.18 to 0.09.
- **Results.** ± is a 95% normal interval over the 48 tasks.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, edit halved | +0.308 ± 0.046 | +0.058 ± 0.034 | −0.034 ± 0.012 | +0.80 ± 0.41 | 0.09 |
| GRPO editor, full edit | +0.407 ± 0.046 | +0.215 ± 0.087 | −0.075 ± 0.012 | +2.44 ± 0.82 | 0.18 |
| LoRA, 26 layers | +0.548 ± 0.033 | −0.016 ± 0.008 | −0.045 ± 0.009 | −1.74 ± 0.31 | 0.007 |

- **Paired differences, method minus the half-size editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 6 comparisons (2 methods, 3 locality measures). Brackets give the 95% bootstrap interval. A positive value means more harm than the half-size editor, except for unrelated-task accuracy, where a negative value means more harm.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, full edit | +0.157 [+0.103, +0.221], Holm p 0.001 | −0.041 [−0.048, −0.035], Holm p 0.001 | +1.645 [+1.214, +2.140], Holm p 0.001 |
| LoRA, 26 layers | −0.074 [−0.113, −0.043], Holm p 0.001 | −0.011 [−0.026, +0.005], Holm p 0.17 | −2.535 [−3.073, −2.040], Holm p 0.001 |

- **Reading.**
  - **Halving the edit reduces the harm on Gemma as well.** The half-size editor causes significantly less harm than the full-size editor on all three measures, by a factor of two to four, and keeps 76% of the on-task gain (+0.308 against +0.407).
  - **On Gemma the half-size editor does not reach LoRA.** LoRA remains significantly more local on general-text loss and on unrelated-task loss, where it lowers the loss while the editor raises it. On unrelated-task accuracy the two do not differ significantly.
  - **H6.** This differs from Qwen, where the half-size editor matched or exceeded LoRA. On Gemma, part of the locality gap to LoRA remains after the edit is halved, so the edit size explains the gap only in part on this target.
- **Limits.** The on-task accuracy differences (for example against LoRA, +0.548) were not tested in pairs. Only one shrink factor was measured. The Gemma editor already chooses small factors (0.25 or 0.5), so halving makes its edits smaller than any factor it was trained to choose. The limits of the earlier locality entries apply.

## 2026-12-27: Phase H, the Editor's Edits at Half Size [analysis/phase_h_locality.json, evaluation/phase_h/clinc_grpo_down_proj_half*]

- **Question (H6).** The Phase G sweep showed that a smaller edit causes much less harm. Does the same hold for the edits the GRPO editor itself chooses, and how local is the editor then compared with LoRA?
- **Method.** The support-selected episodes of the GRPO editor (Phase C, seed 42) on the 50 `clinc150_test` tasks were replayed as in the Phase D entries. After the replay matched the saved loss, each edit was multiplied by 0.5 and then measured with the same locality measures (`scripts/locality.py --shrink 0.5`, `scripts/run_phase_h.ps1`). The edit was halved after the editor chose it, because the editor picks the factor with the lowest support loss and would pick the larger factor again if given a smaller set. The half-size editor is the reference; the other methods are the earlier results on the same tasks. Run on the PC.
- **Replay check.** All 50 edits matched their saved loss and were valid. The mean edit size fell from 0.40 to 0.20.
- **Results.** ± is a 95% normal interval over the 50 tasks.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, edit halved | +0.399 ± 0.045 | +0.038 ± 0.013 | −0.020 ± 0.008 | +0.16 ± 0.08 | 0.20 |
| GRPO editor, full edit | +0.488 ± 0.036 | +0.181 ± 0.074 | −0.076 ± 0.012 | +0.82 ± 0.31 | 0.40 |
| Scripted recipe, factor 0.5 (Phase G) | +0.451 ± 0.038 | +0.097 ± 0.018 | −0.020 ± 0.005 | +0.16 ± 0.03 | 0.24 |
| LoRA, 24 layers | +0.496 ± 0.035 | +0.009 ± 0.002 | −0.024 ± 0.005 | +3.73 ± 0.29 | 0.010 |
| LoRA, layer 18 | +0.514 ± 0.031 | +0.028 ± 0.003 | −0.018 ± 0.006 | +2.40 ± 0.24 | 0.088 |

- **Paired differences, method minus the half-size editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 12 comparisons (4 methods, 3 locality measures). Brackets give the 95% bootstrap interval. A positive value means more harm than the half-size editor, except for unrelated-task accuracy, where a negative value means more harm.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, full edit | +0.143 [+0.090, +0.210], Holm p 0.002 | −0.056 [−0.064, −0.047], Holm p 0.002 | +0.661 [+0.456, +0.920], Holm p 0.002 |
| Scripted recipe, factor 0.5 (Phase G) | +0.059 [+0.039, +0.079], Holm p 0.002 | +0.001 [−0.007, +0.009], Holm p 1.00 | −0.004 [−0.096, +0.059], Holm p 1.00 |
| LoRA, 24 layers | −0.028 [−0.042, −0.017], Holm p 0.002 | −0.004 [−0.013, +0.007], Holm p 1.00 | +3.567 [+3.253, +3.864], Holm p 0.002 |
| LoRA, layer 18 | −0.009 [−0.023, +0.002], Holm p 0.64 | +0.002 [−0.006, +0.011], Holm p 1.00 | +2.242 [+1.979, +2.495], Holm p 0.002 |

- **Reading.**
  - **Halving the edit cuts the harm.** The half-size editor causes significantly less harm than the full-size editor on all three measures, by a factor of four to five, and keeps 82% of the on-task gain (+0.399 against +0.488).
  - **At half size the editor is as local as LoRA on layer 18.** It does not differ significantly from it on general-text loss or unrelated-task accuracy, and its unrelated-task loss is far lower. Only LoRA on 24 layers remains slightly lower on general-text loss.
  - **Against the recipe at factor 0.5.** The half-size editor has a lower general-text loss and the same harm on unrelated tasks, but a smaller on-task gain (+0.399 against +0.451).
  - **H6.** The earlier finding that LoRA is more local than the editor follows mostly from the size of the editor's edit. At a smaller size, the editor matches or exceeds LoRA on locality, at the cost of on-task accuracy.
- **Limits.** The comparison tests only the locality measures in pairs; the on-task accuracy differences (for example against LoRA, about +0.50) were not tested. Only Qwen3.5-0.8B on CLINC150 and one shrink factor were measured. The limits of the earlier locality entries apply.

## 2026-12-26: Phase G, Edit-Size Sweep of the Scripted Recipe [analysis/phase_g_sweep.json, analysis/phase_g_locality.json, evaluation/phase_g/*]

- **Question (H6).** How do the on-task gain and the harm outside the task change with the size of the edit?
- **Method.** The scripted recipe with the `down_proj` scale rule was run on the 50 `clinc150_test` tasks with one fixed scale factor at a time (0.25, 0.5, 1.0, 2.0, 4.0) instead of the usual search over these factors (`scripts/run_phase_g.ps1`, `configs/sweep.yaml`, and the new `--factors` option of `scripts/make_demos.py`). For each task the recipe was applied at layers 14, 16, 18, and 20, and the layer with the best support score was kept. The kept edits were then measured with the locality measures of the Phase D entries (`configs/locality_sweep.yaml`). Factor 1.0 is the reference, since it is the factor the Qwen editors choose most often. Run on the PC.
- **Replay check.** All 250 kept edits were valid and matched their saved loss on replay.
- **Results.** ± is a 95% normal interval over the 50 tasks. Edit size is the norm of the edit relative to the norm of the edited weights.

| Factor | Edit size | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|---|---|
| 0.25 | 0.12 | +0.325 ± 0.041 | +0.025 ± 0.005 | −0.008 ± 0.004 | +0.03 ± 0.01 |
| 0.5 | 0.24 | +0.451 ± 0.038 | +0.097 ± 0.018 | −0.020 ± 0.005 | +0.16 ± 0.03 |
| 1.0 | 0.45 | +0.503 ± 0.034 | +0.245 ± 0.082 | −0.079 ± 0.012 | +0.76 ± 0.15 |
| 2.0 | 0.68 | +0.391 ± 0.057 | +0.340 ± 0.315 | −0.096 ± 0.014 | +1.49 ± 0.46 |
| 4.0 | 1.37 | +0.020 ± 0.065 | +0.920 ± 0.273 | −0.168 ± 0.004 | +6.60 ± 1.12 |

- **Paired differences, factor minus factor 1.0.** Paired bootstrap with 10,000 resamples and Holm correction (4 comparisons for accuracy, 12 for the locality measures). Brackets give the 95% bootstrap interval.

| Factor | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|---|
| 0.25 | −0.178 [−0.219, −0.135], Holm p 0.001 | −0.220 [−0.305, −0.147], Holm p 0.002 | +0.071 [+0.059, +0.083], Holm p 0.002 | −0.722 [−0.880, −0.584], Holm p 0.002 |
| 0.5 | −0.052 [−0.084, −0.021], Holm p 0.001 | −0.148 [−0.226, −0.078], Holm p 0.002 | +0.059 [+0.047, +0.071], Holm p 0.002 | −0.598 [−0.746, −0.464], Holm p 0.002 |
| 2.0 | −0.112 [−0.167, −0.062], Holm p 0.001 | +0.095 [−0.109, +0.413], Holm p 0.62 | −0.017 [−0.032, −0.002], Holm p 0.05 | +0.732 [+0.361, +1.159], Holm p 0.002 |
| 4.0 | −0.483 [−0.543, −0.424], Holm p 0.001 | +0.675 [+0.421, +0.993], Holm p 0.002 | −0.090 [−0.100, −0.079], Holm p 0.002 | +5.842 [+4.835, +6.881], Holm p 0.002 |

- **Reading.**
  - **The gain peaks at factor 1.0.** Every other factor gives a significantly smaller gain. Factor 4.0 removes the gain almost completely.
  - **The harm grows with the edit size.** Factors 0.25 and 0.5 cause significantly less harm than factor 1.0 on all three measures, and factors 2.0 and 4.0 cause more.
  - **Gain against harm.** Factor 0.5 keeps 90% of the gain of factor 1.0 (+0.451 against +0.503) while its harm is two to five times smaller on the three measures.
  - **Comparison with LoRA (not tested).** In the 2026-12-25 locality entry, on the same 50 tasks, the two LoRA references changed the unrelated-task accuracy by −0.024 and −0.018, the unrelated-task loss by +3.73 and +2.40, and the general-text loss by +0.009 and +0.028. Factor 0.5 is close to LoRA on unrelated-task accuracy and far lower on unrelated-task loss, while LoRA remains lower on general-text loss. These values come from separate runs, and no paired test between them was made.
  - **H6.** Much of the locality gap between the editor and LoRA follows from the size of the edit that the editor chooses. A smaller edit trades a small part of the gain for a large reduction of the harm.
- **Limits.** The sweep uses the scripted recipe, not the editor, and only Qwen3.5-0.8B on CLINC150. The limits of the earlier locality entries apply.

## 2026-12-26: Phase F, the Retrained Editors on AG News [analysis/phase_f_ag_news.json]

- **Question.** The same as the TREC entry below: do the editors trained with the `down_proj` scale rule (Phase C, seed 42) work on AG News, and does GRPO help there?
- **Method.** The same as the TREC entry, on the 50 `ag_news_test` tasks with 4 episodes each, compared with the Phase B results on the same tasks. The GRPO editor failed twice on this set before it finished on the third attempt; the cause was not examined. The warm-up run was stopped once at 46 tasks and resumed.

| Method | Valid edits | Accuracy change | Difference from new GRPO | Holm p |
|---|---|---|---|---|
| New GRPO editor | 79.5% | +0.080 | reference | n/a |
| New warm-up editor | 76.0% | +0.063 | −0.017 | 0.12 |
| New GRPO editor, best of 4 | 98% | +0.139 | +0.059 | 0.002 |
| New warm-up editor, best of 4 | 100% | +0.118 | +0.038 | 0.004 |
| Earlier GRPO editor (Phase B) | 94% | +0.046 | −0.034 | 0.03 |
| Earlier GRPO editor, best of 4 | 100% | +0.089 | +0.009 | 1.00 |
| Scripted recipe, best of 8 layers | 100% | +0.141 | +0.061 | 0.002 |
| Scripted recipe, best of 4 layers | 100% | +0.128 | +0.048 | 0.002 |
| In-context learning | n/a | +0.077 | −0.003 | 1.00 |
| LoRA, 24 matrices | 100% | +0.097 | +0.016 | 0.62 |
| LoRA, layer 18 | 100% | +0.107 | +0.027 | 0.08 |

- **Reading.**
  - **GRPO does not help significantly on AG News.** The GRPO editor is 0.017 above the warm-up editor, but the difference is not significant after the Holm correction.
  - **The scale rule helps on AG News.** Unlike on TREC, the new GRPO editor is significantly above the earlier Phase B editor on single episodes, and its best-of-4 score (+0.139) is well above the earlier editor's (+0.089), although this last pair was not tested directly.
  - **The new editors again fail more often** than on CLINC150 (76% to 80% valid edits), as on TREC.
  - **After selection the editor matches the scripted recipe** (+0.139 against +0.141). On single episodes it is level with in-context learning and with both LoRA references. The best-of-4 editor is above these references, but these pairs were not tested directly.
  - AG News remains the hardest of the three datasets: every method gains much less than on CLINC150 or TREC.
- **Note.** One task of the new GRPO editor has no valid edit in any of its 4 episodes, so its edit size and reward are missing (49 of 50 tasks).

## 2026-12-26: Phase D, Locality of the Gemma Seed 44 Editor [analysis/phase_d_gemma_locality_seeds.json, evaluation/phase_d/gemma_grpo_down_proj_seed44*]

- **Question (H6).** Does the Gemma locality result also hold for the seed 44 editor, the one editor left out of the 2026-12-25 seed entry?
- **Setup.** The same measures and replay method as the 2026-12-25 entry (`scripts/locality.py`), applied to the support-selected episodes of the Gemma seed 44 GRPO editor on the 50 `clinc150_test` tasks. The Gemma seed comparison was then recomputed with all three seeds and LoRA. Run on the Mac.
- **Replay check.** None of the 50 edits was invalid, but 3 tasks (`clinc150_test-9`, `-25`, `-41`) did not match their saved loss on replay and were left out, so 47 tasks were used. Together with the 2 tasks already left out for LoRA, the comparison below uses the 45 tasks shared by all methods. For this reason the seed 42 and seed 43 values differ slightly from the 2026-12-25 entry, which used 48 tasks.
- **Results.** ± is a 95% normal interval over the 45 tasks. Edit size is the norm of the edit relative to the norm of the edited weights.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, seed 42 | +0.416 ± 0.047 | +0.212 ± 0.090 | −0.074 ± 0.013 | +2.41 ± 0.87 | 0.16 |
| GRPO editor, seed 43 | +0.377 ± 0.059 | +0.295 ± 0.124 | −0.075 ± 0.016 | +2.34 ± 0.94 | 0.15 |
| GRPO editor, seed 44 | +0.382 ± 0.051 | +0.280 ± 0.089 | −0.091 ± 0.013 | +2.59 ± 0.84 | 0.20 |
| LoRA, 26 layers | +0.540 ± 0.032 | −0.017 ± 0.008 | −0.044 ± 0.009 | −1.76 ± 0.33 | 0.007 |

- **Paired differences, method minus the seed 42 editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 9 comparisons (3 methods, 3 locality measures). Brackets give the 95% bootstrap interval.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, seed 43 | +0.083 [−0.011, +0.195], Holm p 0.47 | −0.000 [−0.011, +0.010], Holm p 1.00 | −0.069 [−0.899, +0.761], Holm p 1.00 |
| GRPO editor, seed 44 | +0.068 [−0.023, +0.148], Holm p 0.50 | −0.016 [−0.029, −0.004], Holm p 0.08 | +0.175 [−0.675, +1.008], Holm p 1.00 |
| LoRA, 26 layers | −0.228 [−0.325, −0.147], Holm p 0.002 | +0.030 [+0.014, +0.046], Holm p 0.003 | −4.177 [−5.142, −3.303], Holm p 0.002 |

- **Reading.**
  - **The seed does not change locality on Gemma.** Neither seed 43 nor seed 44 differs significantly from seed 42 on any measure. The closest case is the unrelated-task accuracy of seed 44, which is 0.016 lower; its bootstrap interval excludes zero, but the difference is not significant after the Holm correction, and it is small next to the gap to LoRA.
  - **H6.** On Gemma, LoRA remains more local than the editor on all three measures, now for all three editor seeds. With the 2026-12-25 entry, the locality conclusion holds for every editor seed on both targets.
- **Limits.** 3 seed 44 tasks failed the replay check, and the cause was not examined. The limits of the earlier locality entries apply: short AG News texts as general text, and 8 TREC tasks with the same prompt format as unrelated tasks.

## 2026-12-26: Phase F, the Retrained Editors on TREC [analysis/phase_f_trec.json]

- **Question.** Do the editors trained with the `down_proj` scale rule (Phase C, seed 42) still work on a new dataset, and does GRPO help there?
- **Method.** The GRPO and warm-up editors were run on the 50 `trec_test` tasks with 4 episodes each (`scripts/run_phase_f.ps1`). Each editor was also scored by keeping, for each task, the episode that does best on the support set. All methods were compared against the new GRPO editor with the paired bootstrap and Holm correction. The other methods are the Phase B results on the same tasks: the earlier GRPO editor (trained before the scale rule), the scripted recipe, in-context learning, and two LoRA references.

| Method | Valid edits | Accuracy change | Difference from new GRPO | Holm p |
|---|---|---|---|---|
| New GRPO editor | 77.5% | +0.170 | reference | n/a |
| New warm-up editor | 81.5% | +0.175 | +0.004 | 0.81 |
| New GRPO editor, best of 4 | 100% | +0.255 | +0.084 | 0.002 |
| New warm-up editor, best of 4 | 98% | +0.247 | +0.077 | 0.002 |
| Earlier GRPO editor (Phase B) | 93% | +0.214 | +0.043 | 0.003 |
| Earlier GRPO editor, best of 4 | 100% | +0.264 | +0.093 | 0.002 |
| Scripted recipe, best of 8 layers | 100% | +0.266 | +0.096 | 0.002 |
| Scripted recipe, best of 4 layers | 100% | +0.267 | +0.097 | 0.002 |
| In-context learning | n/a | +0.158 | −0.012 | 0.81 |
| LoRA, 24 matrices | 100% | +0.198 | +0.027 | 0.18 |
| LoRA, layer 18 | 100% | +0.220 | +0.050 | 0.002 |

- **Reading.**
  - **GRPO does not help on TREC.** The GRPO and warm-up editors have the same accuracy. On CLINC150 GRPO was slightly ahead before selection; on TREC even this small lead is absent.
  - **The new editors fail more often on TREC.** Only 77.5% and 81.5% of their edits are valid, against about 95% on CLINC150 and 93% for the earlier editor on TREC. This explains why the earlier editor is ahead on single episodes. The cause of the failures has not been checked.
  - **Selection closes the gap.** Keeping the best of 4 episodes adds about 0.08 to both new editors. After selection, all editors and the scripted recipe lie between +0.247 and +0.267. The differences among them were not tested.
  - **Against the references.** On single episodes, the new GRPO editor is level with in-context learning and with the 24-matrix LoRA, and below the layer-18 LoRA. After selection it is about 0.10 above in-context learning; this pair was not tested directly. Both LoRA references have a negative mean reward and are rarely counted as a success (2% and 12%), as on CLINC150.
  - The result on TREC agrees with CLINC150: the warm-up provides most of the gain, GRPO adds little, and the editor ends close to the scripted recipe.
- **Note.** One warm-up task has no valid edit, so its edit size and reward are missing (49 of 50 tasks).

## 2026-12-25: Behaviour of the Retrained Editors [analysis/episode_behaviour_down_proj.json]

- **Question (H7).** Do the editors trained with the corrected scale rule (Phases C and E) go beyond the scripted recipe?
- **Method.** The same measure as the 2026-12-14 entry (`scripts/analyze_episodes.py`), on all 200 episodes of each editor on the 50 `clinc150_test` tasks. The script now also counts the `down_proj` scale line as part of the recipe, since the new demonstrations use it; without this change every new editor episode would have counted one new line. The `down_proj` demonstrations score 0% new lines, which checks the measure.

| Run | Valid episodes | Fully on the recipe | Mean share of new lines | Most chosen layers | Most chosen factor |
|---|---|---|---|---|---|
| Qwen warm-up, seed 42 | 192 / 200 | 96.4% | 0.3% | 20, 17, 19 | 1.0 |
| Qwen GRPO, seed 42 | 193 / 200 | 97.4% | 0.3% | 21, 20, 19 | 1.0 |
| Qwen warm-up, seed 43 | 179 / 200 | 98.3% | 0.1% | 20, 17, 18 | 1.0 |
| Qwen GRPO, seed 43 | 194 / 200 | 96.4% | 0.3% | 21, 19, 20 | 1.0 |
| Qwen warm-up, seed 44 | 185 / 200 | 97.8% | 0.1% | 17, 18, 16 | 1.0 |
| Qwen GRPO, seed 44 | 191 / 200 | 0.0% | 12.0% | 19, 20, 18 | 1.0 |
| Gemma warm-up, seed 42 | 189 / 200 | 94.2% | 0.3% | 21, 20, 19 | 0.5 |
| Gemma GRPO, seed 42 | 190 / 200 | 97.4% | 0.2% | 22, 21, 23 | 0.25 |
| Gemma warm-up, seed 43 | 186 / 200 | 99.5% | 0.0% | 21, 17, 19 | 0.5 |
| Gemma GRPO, seed 43 | 195 / 200 | 95.4% | 0.3% | 23, 21, 22 | 0.25 |
| Gemma warm-up, seed 44 | 185 / 200 | 98.9% | 0.1% | 17, 19, 18 | 0.5 |
| Gemma GRPO, seed 44 | 194 / 200 | 0.0% | 12.0% | 21, 19, 22 | 0.5 |
| Qwen GRPO, 120 steps | 190 / 200 | 95.3% | 0.3% | 21, 20, 19 | 1.0 |

- **The seed 44 GRPO editor.** It is the only editor with no episode fully on the recipe. Its new lines are the same in almost every episode: it renames one variable of the recipe (`first`) and stores and prints the result of `final_edit()`. These are changes of wording, not a new editing procedure. Episodes with more than 20% new lines remain rare (1.6% on Qwen, 1.0% on Gemma).
- **Reading.**
  - **H7 is not supported.** No editor writes a new editing procedure, for any seed, on either target, or after 120 GRPO steps. This agrees with the 2026-12-14 entry for the first editors.
  - **What GRPO changes.** On both targets, GRPO narrows the choice of layer to a few later layers (19 to 21 on Qwen, 21 to 23 on Gemma), while the warm-up editors spread over many more layers. On Gemma, the GRPO editors most often choose the smallest factors, 0.25 or 0.5. These patterns repeat across the three seeds.
  - **Whether the narrower layer choice explains the small GRPO gain** of the Phase E entry has not been tested.

## 2026-12-25: Gemma 3 1B Against In-Context Learning and LoRA, All Editor Seeds [analysis/phase_e_gemma_seed43_baselines.json, analysis/phase_e_gemma_seed44_baselines.json, analysis/phase_c_gemma_baselines.json]

- **Question (H2).** Does the gap between the editor and the two baselines on Gemma 3 1B (previous entry) hold for the seed 43 and seed 44 editors?
- **Setup.** The GRPO editors of each seed, with one episode and with the best of their own 4 episodes, against in-context learning and LoRA on all 26 layers, on the same 50 `clinc150_test` tasks. Paired bootstrap with 10,000 resamples and Holm correction over the 3 comparisons of each seed. Run by `scripts/run_checks.ps1`. The seed 42 values come from the previous entry, where the Holm correction covered 7 comparisons.

| Editor | Editor, one episode | Editor, own 4 episodes | In-context learning minus editor | LoRA minus editor |
|---|---|---|---|---|
| Seed 42 | +0.330 | +0.402 | +0.183 [+0.127, +0.241], Holm p 0.001 | +0.200 [+0.147, +0.251], Holm p 0.001 |
| Seed 43 | +0.332 | +0.373 | +0.181 [+0.127, +0.236], Holm p 0.001 | +0.198 [+0.142, +0.250], Holm p 0.001 |
| Seed 44 | +0.324 | +0.377 | +0.189 [+0.132, +0.248], Holm p 0.001 | +0.206 [+0.150, +0.261], Holm p 0.001 |

- **Baselines.** In-context learning +0.513 ± 0.037, LoRA +0.530 ± 0.040.
- **Reading.** The gap is almost the same for the three seeds, so the result that H2 is not supported on Gemma does not depend on the training run. Against the editors with their own 4 episodes, the means still differ by +0.14 for in-context learning and +0.15 to +0.16 for LoRA for seeds 43 and 44; these differences were not tested separately, while for seed 42 they were (+0.111 and +0.128, both Holm p below 0.001).

## 2026-12-25: Phase C, Gemma 3 1B Against In-Context Learning and LoRA [analysis/phase_c_gemma_baselines.json, analysis/phase_c_gemma_baselines_equal_budget.json]

- **Question (H2).** On Gemma 3 1B, is editing weights with the editor competitive with in-context learning and with LoRA?
- **Setup.** All methods on the same 50 `clinc150_test` tasks with Gemma 3 1B. The editor results are those of the 2026-12-20 entry (seed 42, `down_proj` scale, trained on Qwen only).
  - **In-context learning.** The task's few-shot examples are shown in the prompt, with no weight change (`scripts/icl_baseline.py`). Run on the Mac (2026-12-21 commit).
  - **LoRA, 26 layers.** Trained on the few-shot examples of each task, with the learning rate (3e-4) and number of steps (200) chosen in the earlier search (`results/reference_lora_gemma/search_summary.json`). Run on the Mac (2026-12-21 commit).
  - **Scripted recipe.** The recipe with the `down_proj` scale on layers 14 to 21, with the edit of lowest few-shot loss kept, from all 8 layers or from 4 layers (2026-12-24 entry).
- **Results.** Accuracy change, with ± a 95% normal interval over the 50 tasks and invalid episodes counted as 0.

| Method | Accuracy change | Valid edits |
|---|---|---|
| GRPO editor | +0.330 ± 0.047 | 95.0% |
| Warm-up editor | +0.312 ± 0.042 | 94.5% |
| GRPO editor, own 4 episodes | +0.402 ± 0.045 | 100% |
| Warm-up editor, own 4 episodes | +0.400 ± 0.048 | 100% |
| Scripted recipe, selected from 8 layers | +0.441 ± 0.037 | 100% |
| Scripted recipe, selected from 4 layers | +0.431 ± 0.047 | 100% |
| In-context learning | +0.513 ± 0.037 | n/a |
| LoRA, 26 layers | +0.530 ± 0.040 | 100% |

- **Paired differences, method minus the GRPO editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 7 comparisons. Brackets give the 95% bootstrap interval.

| Method | Paired difference | Holm p |
|---|---|---|
| Warm-up editor | −0.018 [−0.048, +0.010] | 0.20 |
| GRPO editor, own 4 episodes | +0.072 [+0.047, +0.100] | 0.001 |
| Warm-up editor, own 4 episodes | +0.070 [+0.030, +0.108] | 0.002 |
| Scripted recipe, selected from 8 layers | +0.111 [+0.070, +0.153] | 0.001 |
| Scripted recipe, selected from 4 layers | +0.101 [+0.050, +0.151] | 0.002 |
| In-context learning | +0.183 [+0.127, +0.241] | 0.001 |
| LoRA, 26 layers | +0.200 [+0.147, +0.251] | 0.001 |

- **Paired differences against the editor with its own 4 episodes.** The same test with the selected GRPO editor as the reference, and Holm correction over the 2 comparisons.
  - In-context learning: +0.111 [+0.057, +0.166], Holm p below 0.001.
  - LoRA, 26 layers: +0.128 [+0.079, +0.175], Holm p below 0.001.
- **Reading.**
  - **H2 is not supported on Gemma.** In-context learning is above the editor by +0.18, and still by +0.11 when the editor keeps the best of its own 4 episodes. Both differences hold after Holm correction. On Qwen, in-context learning was level with the editor on CLINC150 (2026-12-20 entry), so the gap appears only on the model the editor was not trained on.
  - **LoRA** is above the editor by a similar margin, and slightly above in-context learning (+0.017, not tested).
  - **Place of the editor on Gemma.** The editor transfers to Gemma (H5), but it stays below the recipe it learned from and well below the two methods that use the examples directly. A possible explanation is that the editor's choices of layer and scale were tuned on Qwen and fit Gemma less well. This has not been tested.
  - **Earlier task set.** In Phase A, in-context learning reached +0.55 on 20 meta-test tasks with Gemma (2026-12-15 entry). The new value of +0.51 on 50 test tasks is of the same size.
- **Limits.** One editor seed (42) is compared. The Phase E entry shows that the other two seeds reach almost the same accuracy change on Gemma, so the conclusion is unlikely to depend on the seed, but this was not tested against in-context learning or LoRA.

## 2026-12-25: Phase D, Locality Across Editor Seeds [analysis/phase_d_locality_seeds.json, analysis/phase_d_gemma_locality_seeds.json, evaluation/phase_d/*_seed4*]

- **Question (H6).** Does the locality result of the 2026-12-21 and 2026-12-23 entries hold for the editors trained with other seeds in Phase E?
- **Setup.** The same measures and replay method as the earlier locality entries (`scripts/locality.py`), applied to the support-selected episodes of the seed 43 and seed 44 GRPO editors. On Qwen3.5-0.8B, seeds 43 and 44 were measured on the 50 `clinc150_test` tasks; the seed 43 values were reported alone in the 2026-12-24 entry. On Gemma 3 1B, seed 43 was measured. The Gemma seed 44 editor was left out of `configs/locality_gemma.yaml` by mistake, because its records did not exist yet when the seed editors were added; it has been added since and has not been measured yet. Run on the Mac.
- **Replay check.** All 100 new edits matched their saved loss and were valid. On Gemma, the same two tasks as in the 2026-12-23 entry are left out for every method, so the Gemma results use 48 tasks.
- **Qwen3.5-0.8B results.** ± is a 95% normal interval over the 50 tasks. Edit size is the norm of the edit relative to the norm of the edited weights.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, seed 42 | +0.488 ± 0.036 | +0.181 ± 0.074 | −0.076 ± 0.012 | +0.82 ± 0.31 | 0.40 |
| GRPO editor, seed 43 | +0.495 ± 0.033 | +0.182 ± 0.049 | −0.076 ± 0.013 | +0.78 ± 0.29 | 0.40 |
| GRPO editor, seed 44 | +0.506 ± 0.028 | +0.207 ± 0.059 | −0.074 ± 0.013 | +0.82 ± 0.30 | 0.44 |
| LoRA, 24 layers | +0.496 ± 0.035 | +0.009 ± 0.002 | −0.024 ± 0.005 | +3.73 ± 0.29 | 0.010 |
| LoRA, layer 18 | +0.514 ± 0.031 | +0.028 ± 0.003 | −0.018 ± 0.006 | +2.40 ± 0.24 | 0.088 |

- **Qwen, paired differences, method minus the seed 42 editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 12 comparisons (4 methods, 3 locality measures). Brackets give the 95% bootstrap interval.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, seed 43 | +0.001 [−0.071, +0.062], Holm p 1.00 | +0.000 [−0.010, +0.010], Holm p 1.00 | −0.045 [−0.243, +0.132], Holm p 1.00 |
| GRPO editor, seed 44 | +0.026 [−0.045, +0.090], Holm p 1.00 | +0.003 [−0.011, +0.017], Holm p 1.00 | −0.005 [−0.234, +0.209], Holm p 1.00 |
| LoRA, 24 layers | −0.171 [−0.252, −0.106], Holm p 0.002 | +0.052 [+0.038, +0.066], Holm p 0.002 | +2.906 [+2.440, +3.304], Holm p 0.002 |
| LoRA, layer 18 | −0.153 [−0.233, −0.089], Holm p 0.002 | +0.058 [+0.045, +0.070], Holm p 0.002 | +1.581 [+1.126, +1.970], Holm p 0.002 |

- **Gemma 3 1B results.** ± is a 95% normal interval over the 48 tasks.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, seed 42 | +0.407 ± 0.046 | +0.215 ± 0.087 | −0.075 ± 0.012 | +2.44 ± 0.82 | 0.18 |
| GRPO editor, seed 43 | +0.372 ± 0.057 | +0.277 ± 0.118 | −0.072 ± 0.015 | +2.24 ± 0.89 | 0.14 |
| LoRA, 26 layers | +0.548 ± 0.033 | −0.016 ± 0.008 | −0.045 ± 0.009 | −1.74 ± 0.31 | 0.007 |

- **Gemma, paired differences, method minus the seed 42 editor.** Holm correction over the 6 comparisons (2 methods, 3 locality measures).

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, seed 43 | +0.062 [−0.034, +0.166], Holm p 0.62 | +0.003 [−0.009, +0.015], Holm p 1.00 | −0.200 [−0.988, +0.639], Holm p 1.00 |
| LoRA, 26 layers | −0.231 [−0.325, −0.153], Holm p 0.001 | +0.030 [+0.015, +0.046], Holm p 0.001 | −4.180 [−5.137, −3.365], Holm p 0.001 |

- **Reading.**
  - **The seed does not change locality.** On both targets, no editor seed differs from the seed 42 editor on any measure, and all such differences are small next to the gaps to LoRA.
  - **H6.** The conclusions of the earlier entries hold for every seed measured. On Qwen, LoRA is more local on general text and on unrelated-task accuracy and less local on unrelated-task loss. On Gemma, LoRA is more local on all three measures.
  - **Consistency with Phase E.** The seed editors also reach similar on-task gains, which agrees with the small spread between seeds in the Phase E entry.
- **Limits.** The Gemma seed 44 editor has not been measured. The limits of the earlier locality entries apply: short AG News texts as general text, and 8 TREC tasks with the same prompt format as unrelated tasks. A smallest Holm p of 0.002 on Qwen and 0.001 on Gemma is the floor set by 10,000 resamples and the number of comparisons.

## 2026-12-24: Phase D, Locality of the Seed 43 Editor [evaluation/phase_d/clinc_grpo_down_proj_seed43*]

- **Question (H6).** Does the locality result of 2026-12-21 depend on the training seed of the editor?
- **Setup.** The same measures and replay method as the 2026-12-21 entry (`scripts/locality.py`, `configs/locality.yaml`), applied to the support-selected episodes of the seed 43 GRPO editor of Phase E, with Qwen3.5-0.8B on the same 50 `clinc150_test` tasks. Run on the Mac.
- **Replay check.** All 50 edits matched their saved loss and were valid, so all 50 tasks are used.
- **Results.** ± is a 95% normal interval over the 50 tasks. The seed 42 values are copied from the 2026-12-21 entry.

| Editor | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, seed 42 | +0.488 ± 0.036 | +0.181 ± 0.074 | −0.076 ± 0.012 | +0.82 ± 0.31 | 0.40 |
| GRPO editor, seed 43 | +0.495 ± 0.033 | +0.182 ± 0.049 | −0.076 ± 0.013 | +0.78 ± 0.29 | 0.40 |

- **Reading.** The two editors give almost the same values on every measure. The locality result of 2026-12-21 (the editor is less local than LoRA on general text and on unrelated-task accuracy, and more local on unrelated-task loss) therefore does not appear to depend on the seed. The seed 43 editor was not compared with LoRA directly, and no paired test was run between the two seeds.
- **Limits.** The seed 44 editor has not been measured yet.

## 2026-12-24: Phase C, Gemma 3 1B at an Equal Budget [analysis/phase_c_gemma_equal_budget.json, evaluation/phase_c/gemma50_scripted_down_proj_output_select4.jsonl]

- **Question.** On Gemma 3 1B, is the editor level with the scripted recipe when both make the same number of edits per task?
- **Setup.** The same comparison as the equal-budget comparison of Phase B, on Gemma 3 1B and the 50 `clinc150_test` tasks. Both methods use 4 edits per task, and the edit with the lowest loss on the task's few-shot examples is kept.
  - **Editor, own 4 episodes.** The Phase C GRPO editor (seed 42, `down_proj` scale).
  - **Scripted recipe, 4 layers.** The Gemma recipe runs on layers 14 to 21 (2026-12-21 commit), restricted to 4 layers before selection. The selected edits lie on layers 16 (22 tasks), 18 (20) and 20 (8), which agrees with the Phase B set of layers 14, 16, 18 and 20. The exact layer list was not recorded in the result file.
- **Results.** Accuracy change, with ± a 95% normal interval over the 50 tasks and invalid episodes counted as 0.

| Method | Accuracy change | Valid edits |
|---|---|---|
| GRPO editor, own 4 episodes | +0.402 ± 0.045 | 100% |
| Scripted recipe, selected from 4 layers | +0.431 ± 0.047 | 100% |
| Scripted recipe, selected from 8 layers | +0.441 ± 0.037 | 100% |
| Warm-up editor, single episode | +0.312 ± 0.042 | 94.5% |

- **Paired differences, method minus the GRPO editor with its own 4 episodes.** Paired bootstrap with 10,000 resamples and Holm correction over the 3 comparisons. Brackets give the 95% bootstrap interval.
  - Scripted recipe, 4 layers: +0.029 [−0.023, +0.078], Holm p 0.27.
  - Scripted recipe, 8 layers: +0.038 [0.000, +0.075], p 0.049, Holm p 0.10.
  - Warm-up editor, single episode: −0.091 [−0.123, −0.059], Holm p 0.001.
- **Reading.** At an equal budget the recipe is slightly ahead of the editor on Gemma, but the difference is not significant. Even with twice the budget (8 layers), the recipe's lead does not hold after Holm correction. The editor is therefore level with the recipe on Gemma, as it was on CLINC150 with Qwen in Phase B. The large gap to the single-episode warm-up editor comes mostly from selection, as the Phase E entry shows.

## 2026-12-24: Phase E2, GRPO Trained for 120 Steps [analysis/phase_e_qwen_grpo120.json, evaluation/phase_e/qwen50_grpo120*, runs/grpo_down_proj_120/]

- **Question.** Does the GRPO editor improve when it is trained for twice as many steps?
- **Setup.** The seed 42 GRPO run of Phase C was copied and continued from its step 60 checkpoint to step 120, with every other setting unchanged (`configs/grpo_down_proj_120.yaml`). The new editor was then evaluated on the same 50 `clinc150_test` tasks with Qwen3.5-0.8B, 4 episodes per task, and compared with the 60-step editor and the warm-up editor of Phase C. Run by `scripts/run_phase_e2.ps1`, which started on its own when Phase E finished.
- **Training, steps 61 to 120.** Mean clipped reward 0.57 (steps 61 to 90: 0.54; steps 91 to 120: 0.60), against 0.52 over steps 1 to 60. Valid edits 96.5% and accuracy change of valid edits +0.45, both about the same as over the first 60 steps. The KL to the warm-up adapter stayed below 0.045. Training took 10.0 hours.
- **Results.** ± is a 95% normal interval over the 50 tasks, and invalid episodes count as 0.

| Method | Accuracy change | Valid edits |
|---|---|---|
| GRPO editor, 120 steps | +0.428 ± 0.038 | 95.0% |
| GRPO editor, 60 steps | +0.434 ± 0.038 | 96.5% |
| Warm-up editor | +0.414 ± 0.034 | 96.0% |
| GRPO editor, 120 steps, own 4 episodes | +0.497 ± 0.037 | 100% |
| GRPO editor, 60 steps, own 4 episodes | +0.488 ± 0.036 | 100% |
| Warm-up editor, own 4 episodes | +0.488 ± 0.035 | 100% |

- **Paired differences, method minus the 120-step editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 5 comparisons. Brackets give the 95% bootstrap interval.
  - 60-step editor: +0.006 [−0.023, +0.038], Holm p 0.83.
  - Warm-up editor: −0.013 [−0.044, +0.019], Holm p 0.83.
  - The three editors with selection among their own 4 episodes are each above the 120-step editor by +0.061 to +0.069, all with Holm p below 0.004. The selected editors were not compared with each other; their means differ by at most 0.009.
- **Reading.**
  - **No gain from longer training.** The training reward rose in the second 60 steps, but the accuracy change on the test tasks did not. The 120-step editor is level with the 60-step editor, and its valid edit rate is slightly lower.
  - **H3.** The 120-step editor is not clearly above the warm-up editor (+0.013, not significant). Longer GRPO training therefore does not strengthen the small GRPO gain seen in Phase E.
  - **A possible explanation** is that the second half of training fits the training tasks more closely without a better policy for new tasks. This has not been tested.
- **Run notes.** The GRPO step failed four times with exit code 1 (2026-12-24 at 04:07, 12:09, 12:57 and 13:31) and finished on the fifth and last allowed attempt at 14:27, each time resuming from the last checkpoint. No low-memory event was found for these failures, and their cause is not known. The evaluation ran from 14:27 to 16:50.

## 2026-12-24: Phase E, Two More Training Seeds [analysis/phase_e_qwen_seed*.json, analysis/phase_e_gemma_seed*.json, evaluation/phase_e/, runs/grpo_down_proj_seed43/, runs/grpo_down_proj_seed44/]

- **Question (H3).** Is the GRPO editor above its own warm-up editor, and does the answer hold across training seeds?
- **Setup.** The whole Phase C pipeline (warm-up, then 60 GRPO steps, `down_proj` scale) was trained again with seeds 43 and 44, with every other setting unchanged (`configs/warmup_down_proj_seed4*.yaml`, `configs/grpo_down_proj_seed4*.yaml`). The demonstrations of Phase C were reused. Each editor was evaluated on the same 50 `clinc150_test` tasks as in Phase C, 4 episodes per task, with Qwen3.5-0.8B and with Gemma 3 1B. Seed 42 is the Phase C run, analysed again with the same tests. Run by `scripts/run_phase_e.ps1`.
- **GRPO training.**

| Seed | Mean clipped reward | Valid edits | Accuracy change of valid edits | Largest KL | Training time |
|---|---|---|---|---|---|
| 42 (Phase C) | 0.52 | 97.9% | +0.46 | 0.045 | 8.8 h |
| 43 | 0.50 | 96.6% | +0.47 | 0.166 | 9.7 h |
| 44 | 0.49 | 96.0% | +0.46 | 0.048 | 10.2 h |

- **Results.** Accuracy change, with ± a 95% normal interval over the 50 tasks and invalid episodes counted as 0. "Selected" means the episode with the lowest few-shot loss among the editor's own 4 episodes. Valid edit rates are in brackets.

| Target | Seed | GRPO editor | Warm-up editor | GRPO, selected | Warm-up, selected |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 42 | +0.434 ± 0.038 (96.5%) | +0.414 ± 0.034 (96.0%) | +0.488 ± 0.036 | +0.488 ± 0.035 |
| Qwen3.5-0.8B | 43 | +0.417 ± 0.038 (97.0%) | +0.378 ± 0.037 (89.5%) | +0.495 ± 0.033 | +0.476 ± 0.041 |
| Qwen3.5-0.8B | 44 | +0.428 ± 0.035 (95.5%) | +0.399 ± 0.035 (92.5%) | +0.506 ± 0.029 | +0.490 ± 0.036 |
| Gemma 3 1B | 42 | +0.330 ± 0.047 (95.0%) | +0.312 ± 0.042 (94.5%) | +0.402 ± 0.045 | +0.400 ± 0.048 |
| Gemma 3 1B | 43 | +0.332 ± 0.046 (97.5%) | +0.296 ± 0.039 (93.0%) | +0.373 ± 0.054 | +0.422 ± 0.042 |
| Gemma 3 1B | 44 | +0.324 ± 0.050 (97.0%) | +0.308 ± 0.040 (92.5%) | +0.377 ± 0.047 | +0.394 ± 0.040 |

- **Paired differences, method minus the GRPO editor of the same seed.** Paired bootstrap with 10,000 resamples and Holm correction over the 3 comparisons of each run. Brackets give the 95% bootstrap interval.

| Target | Seed | Warm-up editor | GRPO, selected | Warm-up, selected |
|---|---|---|---|---|
| Qwen3.5-0.8B | 42 | −0.019 [−0.051, +0.009], Holm p 0.21 | +0.055, Holm p 0.001 | +0.055, Holm p 0.013 |
| Qwen3.5-0.8B | 43 | −0.040 [−0.078, −0.001], Holm p 0.042 | +0.078, Holm p 0.001 | +0.059, Holm p 0.001 |
| Qwen3.5-0.8B | 44 | −0.029 [−0.059, −0.000], Holm p 0.047 | +0.078, Holm p 0.001 | +0.062, Holm p 0.001 |
| Gemma 3 1B | 42 | −0.018 [−0.048, +0.010], Holm p 0.20 | +0.072, Holm p 0.001 | +0.070, Holm p 0.002 |
| Gemma 3 1B | 43 | −0.036 [−0.067, −0.005], Holm p 0.021 | +0.040, Holm p 0.003 | +0.089, Holm p 0.001 |
| Gemma 3 1B | 44 | −0.015 [−0.049, +0.020], Holm p 0.38 | +0.054, Holm p 0.001 | +0.070, Holm p 0.001 |

- **Reading.**
  - **H3 is weakly supported.** The GRPO editor is above its warm-up editor in all 6 runs, by +0.015 to +0.040. The difference holds at the 0.05 level in 3 of the 6 runs (Qwen seeds 43 and 44, Gemma seed 43) and not in the other 3, so the gain is small and not reliable for a single run.
  - **Much of the gain comes from fewer failed episodes.** For seeds 43 and 44, the warm-up editors end more episodes without an edit (valid edit rates of 89.5% to 93.0%, against 95.5% to 97.5% for GRPO). Counting only valid edits, the GRPO editor is above the warm-up editor by 0.001 to 0.023 in all 6 runs. This comparison is not paired and was not tested.
  - **The gain disappears after selection.** When the best of 4 episodes is chosen by few-shot loss, the GRPO editor is level with or below the warm-up editor (differences of means from −0.049 to +0.019; not tested). Selection helps every editor, by +0.040 to +0.089, and all these gains hold after Holm correction.
  - **The seeds agree on the size of the effect.** The GRPO editors of the three seeds reach +0.417 to +0.434 on Qwen and +0.324 to +0.332 on Gemma, so the Phase C results do not depend much on the seed.
- **Limits.** Three seeds give only a rough idea of the spread between training runs. The Holm correction is applied within each run, not across the 6 runs. The same 50 test tasks are used for every seed, so the spread over tasks and the spread over seeds are not separated.
- **Run notes.** Run as a Windows scheduled task from 2026-12-22 02:26 to 2026-12-24 03:32.
  - **Seed 43.** The GRPO step failed once with exit code 1 (08:27) and finished on the second attempt, resuming from the last checkpoint.
  - **Seed 44.** The GRPO step failed 5 times on 2026-12-22 (21:31 to 23:55), and the runner stopped. Every failure matched a Windows low-memory event (event ID 2004): the training used about 37 GB of committed memory together with the other programs, close to the limit of RAM plus page file (59 GB). The page file was enlarged, which raised the limit to 79 GB, and the step was started again on 2026-12-23. It failed once more at 02:38 and then finished at 07:20.
  - **Interruptions.** The Qwen seed 44 warm-up evaluation stopped when a game was started on the PC (2026-12-23, about 10:17) and was restarted by hand at 13:06, keeping the tasks already done. The Gemma seed 44 warm-up evaluation was also restarted by hand, at 02:14 on 2026-12-24, in the same way.

## 2026-12-23: Phase D, Locality of Edits on Gemma 3 1B [analysis/phase_d_gemma_locality.json, evaluation/phase_d/gemma_*]

- **Question (H6).** Does the locality result of 2026-12-21 hold on a second target model?
- **Setup.** Gemma 3 1B on the same 50 `clinc150_test` tasks, with the same measures and replay method as the Qwen run (`scripts/locality.py`, `configs/locality_gemma.yaml`).
  - **Editor and recipe edits.** Replayed from the support-selected episodes of the GRPO editor and of the scripted recipe in the Phase C Gemma runs.
  - **LoRA edits.** Retrained with seed 42 on all 26 layers, with the learning rate (3e-4) and number of steps (200) chosen in the earlier search (`results/reference_lora_gemma/search_summary.json`).
  - **Replay check.** All 100 editor and recipe edits matched their saved loss and were valid. Of the 50 LoRA edits, 48 matched exactly. On tasks 5 and 6 the retrained LoRA was much better than the saved one (loss 0.38 against 0.85, and 0.26 against 0.74). These two tasks are left out for every method, so all results below use 48 tasks. The reason for the difference was not found.
- **Results.** ± is a 95% normal interval over the 48 tasks. Edit size is the norm of the edit relative to the norm of the edited weights.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, `down_proj` scale | +0.407 ± 0.046 | +0.215 ± 0.087 | −0.075 ± 0.012 | +2.44 ± 0.82 | 0.18 |
| Scripted recipe, `down_proj` scale, selected | +0.441 ± 0.038 | +0.252 ± 0.084 | −0.073 ± 0.011 | +1.15 ± 0.43 | 0.18 |
| LoRA, 26 layers | +0.548 ± 0.033 | −0.016 ± 0.008 | −0.045 ± 0.009 | −1.74 ± 0.31 | 0.007 |

- **Paired differences, method minus the GRPO editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 6 comparisons (2 methods, 3 locality measures). Brackets give the 95% bootstrap interval.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| Scripted recipe | +0.037 [−0.067, +0.139], Holm p 0.94 | +0.002 [−0.013, +0.016], Holm p 0.94 | −1.29 [−2.17, −0.45], Holm p 0.010 |
| LoRA, 26 layers | −0.231 [−0.325, −0.153], Holm p 0.001 | +0.030 [+0.015, +0.046], Holm p 0.001 | −4.18 [−5.14, −3.37], Holm p 0.001 |

- **Reading.**
  - **Larger on-task gain for LoRA.** Unlike on Qwen, the methods do not reach a similar on-task gain: LoRA is ahead by about 0.14. The locality measures are therefore compared at different effect sizes, which favours neither side in an obvious way.
  - **H6 is not supported on Gemma.** LoRA is more local than the editor on all three measures, and all three differences hold after Holm correction. On Qwen the editor was ahead on unrelated-task loss; on Gemma it is behind on that measure too.
  - **LoRA lowers the loss on the unrelated tasks.** On Qwen the 24-layer LoRA raised it by 3.73, while on Gemma the 26-layer LoRA lowers it by 1.74. A possible explanation is that the Gemma LoRA also learns the answer format, which helps any task with the same prompt. This has not been tested.
  - **Editor and recipe.** They are level on general text and on unrelated-task accuracy. The recipe raises the unrelated-task loss about half as much as the editor (+1.15 against +2.44), a difference that holds after Holm correction. On Qwen the two were level on every measure.
  - **Edit size.** The editor and recipe edits are about 25 times larger, relative to the weights, than the LoRA edits.
- **Limits.** The same probes as on Qwen: short AG News texts and 8 TREC tasks with the same prompt format. Two tasks were removed because the LoRA retraining did not reproduce the saved result. A smallest Holm p of 0.001 is the floor set by 10,000 resamples and 6 comparisons.

## 2026-12-21: Phase D, Locality of Edits [analysis/phase_d_locality.json, evaluation/phase_d/]

- **Question (H6).** Do the editor's edits change the target less outside their own task than LoRA does?
- **Setup.** Qwen3.5-0.8B on the 50 `clinc150_test` tasks, one edit per task, run by `scripts/run_phase_d.ps1` (`scripts/locality.py`, `configs/locality.yaml`).
  - **Editor and recipe edits.** Rebuilt by replaying the saved code of each episode through the kernel, without the editor model. The episodes are the support-selected ones of the new GRPO editor (Phase C), the old GRPO editor (Phase B) and the scripted recipe (Phase B).
  - **LoRA edits.** Retrained with seed 42 and the learning rate and number of steps chosen in the earlier searches, for LoRA on all 24 layers and on layer 18.
  - **Replay check.** Each rebuilt edit was scored again on its held-out examples and compared with the saved loss (tolerance 0.01). All 250 edits matched and were valid, so all 50 tasks are used for every method.
- **Measures.** Each is the value with the edit minus the value without it.
  - **General text:** mean next-token loss on 64 fixed AG News texts, without the classification prompt.
  - **Unrelated tasks:** mean accuracy and loss on the held-out examples of the first 8 `trec_test` tasks, each with its own codes.
- **Results.** ± is a 95% normal interval over the 50 tasks. Edit size is the norm of the edit relative to the norm of the edited weights.

| Method | On-task accuracy change | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks | Edit size |
|---|---|---|---|---|---|
| GRPO editor, `down_proj` scale | +0.488 ± 0.036 | +0.181 ± 0.074 | −0.076 ± 0.012 | +0.82 ± 0.31 | 0.40 |
| GRPO editor, old scale | +0.473 ± 0.039 | +0.203 ± 0.081 | −0.051 ± 0.014 | +0.70 ± 0.35 | 0.40 |
| Scripted recipe, selected from 8 layers | +0.505 ± 0.035 | +0.184 ± 0.045 | −0.076 ± 0.015 | +0.93 ± 0.35 | 0.48 |
| LoRA, 24 layers | +0.496 ± 0.035 | +0.010 ± 0.002 | −0.024 ± 0.005 | +3.73 ± 0.29 | 0.010 |
| LoRA, layer 18 | +0.514 ± 0.032 | +0.028 ± 0.003 | −0.018 ± 0.006 | +2.40 ± 0.24 | 0.088 |

- **Paired differences, method minus the new GRPO editor.** Paired bootstrap with 10,000 resamples and Holm correction over the 12 comparisons (4 methods, 3 locality measures). Brackets give the 95% bootstrap interval.

| Method | Loss change, general text | Accuracy change, unrelated tasks | Loss change, unrelated tasks |
|---|---|---|---|
| GRPO editor, old scale | +0.022 [−0.082, +0.135], Holm p 1.00 | +0.026 [+0.009, +0.042], Holm p 0.012 | −0.120 [−0.382, +0.153], Holm p 1.00 |
| Scripted recipe | +0.003 [−0.074, +0.070], Holm p 1.00 | +0.000 [−0.013, +0.014], Holm p 1.00 | +0.102 [−0.164, +0.369], Holm p 1.00 |
| LoRA, 24 layers | −0.171 [−0.252, −0.106], Holm p 0.002 | +0.052 [+0.038, +0.066], Holm p 0.002 | +2.906 [+2.440, +3.304], Holm p 0.002 |
| LoRA, layer 18 | −0.153 [−0.233, −0.089], Holm p 0.002 | +0.058 [+0.045, +0.070], Holm p 0.002 | +1.581 [+1.126, +1.970], Holm p 0.002 |

- **Reading.**
  - **Same effect on the task.** All five methods reach a similar on-task gain (+0.47 to +0.51), so the locality measures are compared at a similar effect size.
  - **H6 is not supported on two of three measures.** The editor's edits raise the loss on general text 6 to 18 times more than LoRA, and they cost more accuracy on the unrelated tasks (−0.076 against about −0.02). Both differences hold after Holm correction.
  - **One measure favours the editor.** LoRA raises the loss on the unrelated tasks 3 to 4.5 times more than the editor, while its accuracy on them drops less. A possible explanation is that LoRA makes the codes of its own task more likely in every prompt, which lowers the probability of other answers without often changing the chosen code. This has not been tested.
  - **Editor and recipe.** The editors and the recipe are level on every measure, except that the old editor loses slightly less accuracy on the unrelated tasks. This agrees with the behaviour analysis (2026-12-14 entry): the editor applies the recipe.
  - **Edit size.** The editor and recipe edits are about 40 times larger, relative to the weights, than the 24-layer LoRA edits. This may explain their larger effect on general text, but it was not tested separately.
- **Limits.** The general text is short news text from AG News, and the unrelated tasks are 8 TREC tasks with the same prompt format. A smallest Holm p of 0.002 is the floor set by 10,000 resamples and 12 comparisons. The run took about 3 hours, from 2026-12-21 02:10 to 05:12.

## 2026-12-20: Phase C, Editor Retrained with the Corrected Scale Rule [analysis/phase_c_gemma_editor.json, analysis/phase_c_qwen_editor.json, warmup_down_proj/, grpo_down_proj/]

- **Setup.** The scale rule found in the 2026-12-18 entry was applied to the whole training pipeline, with every other setting unchanged (seed 42, configs `warmup_down_proj.yaml` and `grpo_down_proj.yaml`):
  - **Demonstrations.** The scripted recipe with the `down_proj` scale on the same 200 warm-up tasks and layers 14 to 21: 1,600 episodes, 100% valid, 98.2% with positive reward, mean accuracy change +0.43 (the old demonstrations: 90.2% positive, +0.40).
  - **Warm-up.** 358 training and 40 validation demonstrations. Validation loss fell from 0.968 to 0.0096 in 35 minutes.
  - **GRPO.** 60 steps, as in the first run, starting from the new warm-up adapter. Mean clipped reward 0.52, valid edits 97.9%, accuracy change of valid edits +0.46. The KL to the warm-up adapter stayed below 0.045 at every step. The run took 8.8 hours of training time.
  - **Evaluation.** Both new editors on 50 tasks of `clinc150_test`, 4 episodes per task, with Qwen3.5-0.8B and with Gemma 3 1B. The editors were trained on Qwen only.
- **Intervals.** ± is a 95% normal interval over the 50 tasks, and invalid episodes count as 0. Bootstrap and Holm correction are not implemented yet.
- **Gemma 3 1B, accuracy change.**

| Method | Accuracy change | Valid edits |
|---|---|---|
| Warm-up editor, `down_proj` scale | +0.312 ± 0.042 | 94.5% |
| GRPO editor, `down_proj` scale | +0.330 ± 0.047 | 95.0% |
| GRPO editor, `down_proj` scale, own 4 episodes | +0.402 ± 0.045 | 100% |

- **Gemma, paired differences, method minus the new GRPO editor.** Warm-up editor −0.018 ± 0.029; GRPO editor with its own 4 episodes +0.072 ± 0.027.
- **Qwen3.5-0.8B, CLINC150 test.** The old methods are the Phase B results on the same 50 tasks.

| Method | Accuracy change | Paired, method minus new GRPO editor |
|---|---|---|
| GRPO editor, `down_proj` scale | +0.434 ± 0.038 | |
| Warm-up editor, `down_proj` scale | +0.414 ± 0.034 | −0.019 ± 0.031 |
| GRPO editor, `down_proj` scale, own 4 episodes | +0.488 ± 0.036 | +0.055 ± 0.020 |
| GRPO editor, old scale | +0.419 ± 0.044 | −0.015 ± 0.043 |
| Warm-up editor, old scale | +0.374 ± 0.037 | −0.059 ± 0.030 |
| GRPO editor, old scale, own 4 episodes | +0.473 ± 0.039 | +0.040 ± 0.044 |
| Scripted recipe, selected from 8 layers | +0.505 ± 0.034 | +0.071 ± 0.031 |
| In-context learning | +0.473 ± 0.042 | +0.040 ± 0.050 |
| LoRA, 24 layers | +0.496 ± 0.035 | +0.063 ± 0.045 |

- **Reading.**
  - **H5.** With the corrected scale rule, the editor improves Gemma 3 1B by +0.33 without any training on Gemma. With the old rule it reached −0.07 (2026-12-10 entry). The two numbers come from different task sets (20 meta-test tasks before, 50 test tasks now), so their difference is not a paired result.
  - **H5b.** The transfer failure was caused by the scale rule. Correcting it in the recipe alone (2026-12-18 entry) and in the trained editor both turn a loss on Gemma into a clear gain.
  - **Cost on Qwen.** None. The new GRPO editor is level with the old one (+0.015 ± 0.043 in favour of the new one), and the new warm-up editor is above the old one (+0.040).
  - **H3.** The new GRPO editor is level with its own warm-up editor on Qwen (+0.019 ± 0.031) and on Gemma (+0.018 ± 0.029). With the old scale rule, GRPO was above warm-up on CLINC150 in Phase B. The GRPO gain therefore does not hold up across the two training runs.
  - **Selection.** Choosing among the editor's own 4 episodes by few-shot loss adds +0.055 on Qwen and +0.072 on Gemma, as it did for the old editor.
  - **Baselines.** On Qwen, the support-selected recipe and LoRA-24 remain above the new GRPO editor, and in-context learning is level with it, as in Phase B.
- **Run notes.** Run by `scripts/run_phase_c_pc.ps1` as a Windows scheduled task, from 2026-12-19 19:59 to 2026-12-20 20:49. It was stopped by hand after the second GRPO step and resumed from the checkpoint. The Gemma scripted recipe, in-context learning and LoRA baselines on the same 50 test tasks were planned for the Mac and are not part of this entry, so the Gemma comparison covers the editors only.

## 2026-12-19: Phase B, 50 Tasks per Set [analysis/phase_b_clinc.json, analysis/phase_b_trec.json, analysis/phase_b_ag_news.json, analysis/phase_b_*_equal_budget.json]

- **Setup.** Every Phase A method except the untrained editor and Gemma, on 50 tasks of `clinc150_test`, `trec_test` and `ag_news_test` with Qwen3.5-0.8B, as planned in Phase B of the [experiment program](../notes/.notes/plan/experiments/README.md). CLINC150 uses the separate test split, so all 50 tasks are new. On TREC and AG News the first 20 tasks are the Phase A tasks and 30 are new. Two comparisons with an equal budget of 4 edits per task were added, both chosen by the lowest loss on the task's few-shot examples:
  - **Scripted recipe, 4 layers:** the support-selected recipe restricted to layers 14, 16, 18 and 20.
  - **Editor, own 4 episodes:** the editor's 4 episodes of a task, of which the valid one with the lowest few-shot loss is kept.
- **Intervals.** ± is a 95% normal interval over the 50 tasks, and invalid episodes count as 0. The paired bootstrap and the Holm correction required by the statistical rules are not implemented yet, so a difference near the edge of its interval may not hold after correction.
- **Accuracy change.**

| Method | CLINC150 | TREC | AG News |
|---|---|---|---|
| Warm-up editor | +0.374 ± 0.037 | +0.174 ± 0.027 | +0.033 ± 0.018 |
| GRPO editor | +0.419 ± 0.044 | +0.214 ± 0.026 | +0.046 ± 0.027 |
| Warm-up editor, own 4 episodes | +0.477 ± 0.037 | +0.260 ± 0.031 | +0.082 ± 0.029 |
| GRPO editor, own 4 episodes | +0.473 ± 0.039 | +0.264 ± 0.027 | +0.089 ± 0.033 |
| Scripted recipe, random layer | +0.385 ± 0.032 | +0.207 ± 0.024 | +0.059 ± 0.021 |
| Scripted recipe, selected from 4 layers | +0.486 ± 0.037 | +0.267 ± 0.028 | +0.128 ± 0.030 |
| Scripted recipe, selected from 8 layers | +0.505 ± 0.034 | +0.266 ± 0.024 | +0.142 ± 0.030 |
| In-context learning | +0.473 ± 0.042 | +0.158 ± 0.024 | +0.077 ± 0.020 |
| LoRA, 24 layers | +0.496 ± 0.035 | +0.198 ± 0.027 | +0.097 ± 0.028 |
| LoRA, layer 18 only | +0.514 ± 0.031 | +0.220 ± 0.023 | +0.108 ± 0.023 |

- **Valid edits.** GRPO editor 97.5%, 93.0% and 94.0%; warm-up editor 96.5%, 84.5% and 73.5% (CLINC150, TREC, AG News). The scripted recipe and the LoRA references are always valid.
- **Paired differences, method minus GRPO editor.**

| Method | CLINC150 | TREC | AG News |
|---|---|---|---|
| Warm-up editor | −0.044 ± 0.037 | −0.040 ± 0.020 | −0.014 ± 0.023 |
| Scripted recipe, random layer | −0.033 ± 0.028 | −0.007 ± 0.017 | +0.013 ± 0.020 |
| Scripted recipe, selected from 8 layers | +0.086 ± 0.045 | +0.053 ± 0.021 | +0.095 ± 0.031 |
| In-context learning | +0.055 ± 0.058 | −0.055 ± 0.027 | +0.031 ± 0.028 |
| LoRA, 24 layers | +0.078 ± 0.048 | −0.016 ± 0.028 | +0.050 ± 0.030 |
| LoRA, layer 18 only | +0.095 ± 0.049 | +0.007 ± 0.027 | +0.061 ± 0.027 |

- **Paired differences at an equal budget, method minus GRPO editor with its own 4 episodes.**

| Method | CLINC150 | TREC | AG News |
|---|---|---|---|
| Scripted recipe, selected from 4 layers | +0.012 ± 0.040 | +0.003 ± 0.022 | +0.039 ± 0.032 |
| Warm-up editor, own 4 episodes | +0.004 ± 0.042 | −0.004 ± 0.022 | −0.007 ± 0.040 |
| Scripted recipe, selected from 8 layers | +0.031 ± 0.036 | +0.003 ± 0.018 | +0.053 ± 0.036 |

- **Reading.**
  - **H1.** The gap between the editor and the support-selected recipe in Phase A comes mostly from selection over several edits. When both choose among 4 edits by the same rule, the editor and the recipe are level on CLINC150 and TREC. On AG News the recipe stays above the editor (+0.039 ± 0.032). The Phase A caution applies here: the recipe writes the texts with `repr` and cannot fail on quoting, while 6% of the GRPO editor's AG News episodes are invalid. The editor does not beat the recipe on any set, so H1 is not supported.
  - **Selection.** Choosing among the editor's own 4 episodes by few-shot loss adds +0.043 to +0.055 on every set, and every interval excludes 0.
  - **H3.** GRPO is above the warm-up editor on CLINC150 and TREC, with intervals that exclude 0, and level on AG News. After selection among 4 episodes the two editors are level on all sets. This is a single training seed.
  - **Random layer.** The GRPO editor is above the recipe on a random layer on CLINC150 (+0.033 ± 0.028) and level on TREC and AG News. Phase A, with 20 tasks, found it level on all sets.
  - **H2.** In-context learning is level with the GRPO editor on CLINC150, below it on TREC, and slightly above it on AG News. H2 remains mixed.
  - **LoRA.** LoRA on layer 18 alone is above the GRPO editor on CLINC150 and AG News and level on TREC, as in Phase A.
- **Run notes.** The run took from 2026-12-16 to 2026-12-19. The runner stopped without an error three times, each time when the remote terminal it had been started from was closed, and was resumed with `run_phase_b.ps1 -From`. From 2026-12-19 it ran as a Windows scheduled task and was not interrupted again. The TREC GRPO and AG News warm-up editor steps each failed once with exit code 1 and finished on the second attempt. The cause was not recorded. Finished tasks are kept on resume, so each interruption repeated at most the task in progress.

## 2026-12-18: Phase C, Scale Rule of the Scripted Recipe [analysis/phase_c_gemma_scale.json, analysis/phase_c_qwen_scale.json]

- **Setup.** The scripted recipe on the 20 CLINC150 meta-test tasks, with Gemma 3 1B and Qwen3.5-0.8B, once with the old scale rule (the norm of the layer output) and once with the new rule (the norm of the `down_proj` output). Each task runs on layers 14 to 21, and the support-selected version keeps the layer with the lowest few-shot loss. Run by `scripts/run_phase_c_mac.sh`.
- **Accuracy change** (± is a 95% normal interval over the 20 tasks; paired differences are against the old rule on a random layer).

| Method | Gemma 3 1B | Paired | Qwen3.5-0.8B | Paired |
|---|---|---|---|---|
| Old rule, random layer | −0.027 ± 0.072 | | +0.366 ± 0.049 | |
| Old rule, support-selected | +0.135 ± 0.127 | +0.161 ± 0.093 | +0.480 ± 0.063 | +0.114 ± 0.034 |
| New rule, random layer | +0.339 ± 0.076 | +0.366 ± 0.047 | +0.383 ± 0.049 | +0.017 ± 0.013 |
| New rule, support-selected | +0.468 ± 0.113 | +0.495 ± 0.082 | +0.457 ± 0.062 | +0.091 ± 0.032 |

- **Reading.** On Gemma the new rule turns the recipe from a small loss into a gain of +0.34 on a random layer. On Qwen it changes little (+0.017 ± 0.013 on a random layer). The new rule was therefore used to retrain the editor (2026-12-20 entry).

## 2026-12-15: Phase A Baselines [analysis/phase_a_clinc.json, analysis/phase_a_trec.json, analysis/phase_a_ag_news.json, analysis/phase_a_gemma.json]

- **Setup.** The first 20 tasks of CLINC150 meta-test, TREC and AG News with Qwen3.5-0.8B, and CLINC150 meta-test with Gemma 3 1B, as planned in Phase A of the [experiment program](../notes/.notes/plan/experiments/README.md). The new baselines are:
  - **Scripted recipe, random layer:** the recipe of the warm-up demonstrations run once on each of the layers 14 to 21. The mean over the 8 layers is the expected result of a randomly chosen layer.
  - **Scripted recipe, support-selected layer:** of those 8 runs, the one with the lowest loss on the task's few-shot examples. This rule uses only the few-shot examples, but it applies 8 edits per task while an editor episode commits to one.
  - **In-context learning:** the target answers with the few-shot examples in its prompt, without any weight change.
  - **Layer-18 LoRA:** rank 8 on the down projection of layer 18 only, the same single matrix the GRPO editor edits most often. Its settings were searched again on 20 meta-train tasks and chosen by accuracy change (learning rate 3e-4, 100 steps).
  - **Untrained editor:** Qwen3.5-9B without the adapter, 4 episodes per task.
- **Accuracy change** (± is a 95% normal interval over the 20 tasks; invalid episodes count as 0).

| Method | CLINC150 | TREC | AG News | Gemma |
|---|---|---|---|---|
| Untrained editor | −0.002 ± 0.004 | −0.003 ± 0.005 | −0.003 ± 0.006 | not run |
| Warm-up editor | +0.370 ± 0.065 | +0.166 ± 0.046 | +0.037 ± 0.032 | −0.086 ± 0.081 |
| GRPO editor | +0.369 ± 0.066 | +0.201 ± 0.039 | +0.053 ± 0.050 | −0.070 ± 0.095 |
| Scripted recipe, random layer | +0.366 ± 0.049 | +0.198 ± 0.036 | +0.071 ± 0.036 | −0.027 ± 0.072 |
| Scripted recipe, support-selected layer | +0.480 ± 0.063 | +0.242 ± 0.039 | +0.161 ± 0.054 | +0.135 ± 0.127 |
| In-context learning | +0.497 ± 0.076 | +0.161 ± 0.037 | +0.064 ± 0.035 | +0.552 ± 0.077 |
| LoRA, 24 layers | +0.441 ± 0.067 | +0.199 ± 0.044 | +0.114 ± 0.055 | +0.531 ± 0.077 |
| LoRA, layer 18 only | +0.497 ± 0.072 | +0.223 ± 0.035 | +0.134 ± 0.031 | not run |

- **Paired differences, method minus GRPO editor.**

| Method | CLINC150 | TREC | AG News | Gemma |
|---|---|---|---|---|
| Untrained editor | −0.371 ± 0.065 | −0.204 ± 0.039 | −0.056 ± 0.050 | not run |
| Scripted recipe, random layer | −0.003 ± 0.040 | −0.004 ± 0.020 | +0.018 ± 0.041 | +0.044 ± 0.038 |
| Scripted recipe, support-selected layer | +0.111 ± 0.060 | +0.041 ± 0.032 | +0.108 ± 0.059 | +0.205 ± 0.114 |
| In-context learning | +0.128 ± 0.063 | −0.041 ± 0.037 | +0.011 ± 0.048 | +0.622 ± 0.079 |
| LoRA, layer 18 only | +0.128 ± 0.080 | +0.021 ± 0.039 | +0.081 ± 0.050 | not run |

- **Reading.**
  - The untrained editor produced a valid edit in 2.5% to 3.7% of episodes and never improved the target, so training is what makes the editor work.
  - The GRPO editor matches the scripted recipe on a random layer on all four sets. Its learned choice of layer and factor adds nothing measurable over the recipe it was trained to imitate.
  - The support-selected recipe is above the GRPO editor on all four sets, and every interval excludes 0. H1 is therefore refuted at Phase A strength, with the caveat that the rule applies 8 edits per task.
  - LoRA on the same single matrix is above the editor on CLINC150 and AG News and level on TREC, so the gap is not caused by the one-matrix edit budget.
  - In-context learning is above the editor on CLINC150 and Gemma, below it on TREC, and level on AG News. H2 is mixed.
- **Run notes.** The CLINC150 untrained-editor run was stopped once by hand and restarted with `run_phase_a.ps1 -From "clinc untrained editor"`. The 4 tasks finished before the stop were kept.

## 2026-12-14: Behaviour Analysis of Editor Episodes [analysis/episode_behaviour.json]

- **Method.** `scripts/analyze_episodes.py` compares every code line of the valid episodes with the four cells of the scripted recipe used for the warm-up demonstrations (numbers in a line are ignored, so a different layer or factor still counts as the recipe). The demonstrations themselves score 0% new lines, which checks the measure.

| Run | Valid episodes | Fully on the recipe | Mean share of new lines | Most chosen layers | Most chosen factor |
|---|---|---|---|---|---|
| CLINC150 warm-up | 72 / 80 | 94.4% | 0.4% | 17, 16, 15 | 0.5 |
| CLINC150 GRPO | 79 / 80 | 93.7% | 0.6% | 17, 18, 19 | 0.25 |
| TREC warm-up | 63 / 80 | 98.4% | 0.0% | 17, 16, 19 | 0.25 |
| TREC GRPO | 74 / 80 | 98.6% | 0.1% | 18, 19, 17 | 0.25 |
| AG News warm-up | 52 / 80 | 88.5% | 0.8% | 16, 17, 19 | 0.25 |
| AG News GRPO | 76 / 80 | 98.7% | 0.4% | 18, 19, 17 | 0.25 |
| Gemma warm-up | 77 / 80 | 89.6% | 1.7% | 22, 21, 17 | 0.25 |
| Gemma GRPO | 76 / 80 | 97.4% | 0.6% | 21, 19, 18 | 0.25 |

- **Reading.** The editors run the scripted recipe and change only the layer and the scale factor. GRPO narrowed both choices (layers 17 to 19, factor 0.25) and made the editor follow the recipe more strictly. No editor wrote a new editing procedure. Whether the learned choices are better than a fixed rule is tested in Phase A of the [experiment program](../notes/.notes/plan/experiments/README.md).

## 2026-12-14: Task Generalization, TREC and AG News [evaluation/trec_comparison.json, evaluation/ag_news_comparison.json]

- **Setup.** The first 20 tasks of `trec_test` (K = 6, short questions) and `ag_news_test` (K = 4, news texts about 5 times longer than CLINC150 queries), with Qwen3.5-0.8B as the target. Neither dataset was used in training. Each editor ran 4 episodes per task. The LoRA reference reuses the settings chosen on CLINC150 meta-train tasks (learning rate 1e-4, 200 steps). Unedited accuracy is 0.17 on TREC and 0.22 on AG News. Accuracy change counts an invalid edit as 0.

| Dataset | Method | Accuracy change | Best of 4 | Valid edits | Reward > 0 | Reward of valid edits |
|---|---|---|---|---|---|---|
| TREC | Warm-up editor | +0.166 ± 0.046 | +0.268 ± 0.045 | 78.8% | 63.8% | 0.21 ± 0.13 |
| TREC | GRPO editor | +0.201 ± 0.039 | +0.270 ± 0.042 | 92.5% | 80.0% | 0.24 ± 0.08 |
| TREC | Few-shot LoRA | +0.199 ± 0.044 | +0.199 ± 0.044 | 100% | 0% | −2.27 ± 0.44 |
| AG News | Warm-up editor | +0.037 ± 0.032 | +0.115 ± 0.044 | 65.0% | 13.8% | −0.37 ± 0.22 |
| AG News | GRPO editor | +0.053 ± 0.050 | +0.113 ± 0.046 | 95.0% | 23.7% | −0.36 ± 0.20 |
| AG News | Few-shot LoRA | +0.114 ± 0.055 | +0.114 ± 0.055 | 100% | 0% | −2.90 ± 0.57 |

- **Paired differences, GRPO minus warm-up.** TREC: accuracy change +0.036 ± 0.032, reward > 0 +0.163 ± 0.125. AG News: accuracy change +0.016 ± 0.043, reward > 0 +0.100 ± 0.148.
- **Reading.** Both editors transfer to TREC: GRPO matches the LoRA reference on average and its best of four is higher, and TREC is the only evaluation where GRPO improves accuracy over the warm-up editor by a margin close to significance. On AG News all methods gain little, and the editors gain less than LoRA. GRPO's clearest effect is again reliability: on AG News the warm-up editor failed to produce an edit in 28 of 80 episodes, mostly because it wrapped texts with apostrophes in single quotes and its code failed with `SyntaxError`, while GRPO failed in 4. The LoRA reference raised the held-out loss in every task of both datasets, as on CLINC150.
- **Run notes.** The runs were interrupted several times: twice by Windows Update restarts and, most likely, by the console window being paused (Windows QuickEdit mode). `scripts/run_generalization.ps1` resumes from the last saved task, so finished tasks were kept and an interrupted task was run again from its start. One attempt of the AG News warm-up run ended with exit code 1 and was retried.

## 2026-12-11: AG News Text Cleaning

Not a result, but it changes the AG News tasks. The raw AG News texts contain storage leftovers: backslashes (`\$70bn`, `left-wing\President`) in 11% of the texts of the first 20 test tasks, and HTML codes (`#39;`, `&lt;b&gt;`) in 27%. In a first run of the warm-up editor (4 tasks, 16 episodes), the editor copied these texts into Python strings, its code failed with `SyntaxError`, and 6 of 16 episodes ended without an edit. The loader now decodes HTML codes, removes HTML tags, turns `\$` into `$` and other backslashes into spaces (`clean_text` in `data/sources/ag_news.py`). The rebuilt `ag_news_test` has the same examples and codes in all 50 tasks; only the text changed. The CLINC150 and TREC task files are unchanged. The 4 uncleaned results were discarded and are not reported.

## 2026-12-10: Gemma 3 1B Transfer [evaluation/gemma_comparison.json]

- **Setup.** The same 20 `clinc150_meta_test` tasks with Gemma 3 1B as the target, a model the editors never saw in training. The editors are the ones trained on Qwen3.5-0.8B, with 4 episodes per task. The LoRA reference was searched again on Gemma (learning rate 3e-4, 200 steps) [reference_lora_gemma/search_summary.json]. The unedited Gemma answers the first listed code almost always (mean accuracy 0.23, mean held-out loss 6.5), so rewards are on a larger scale than with Qwen and are not comparable across targets.

| Method | Accuracy change | Best of 4 | Valid edits | Reward > 0 | Reward of valid edits | Relative norm |
|---|---|---|---|---|---|---|
| Warm-up editor | −0.086 ± 0.081 | +0.062 ± 0.111 | 96.3% | 32.5% | −3.66 ± 2.12 | 3.8 million (mean) |
| GRPO editor | −0.070 ± 0.095 | +0.048 ± 0.121 | 95.0% | 25.0% | −3.05 ± 1.89 | 898 ± 298 |
| Few-shot LoRA | +0.531 ± 0.077 | +0.531 ± 0.077 | 100% | 100% | 5.71 ± 0.97 | 0.007 |

- **Paired differences against the warm-up editor.** GRPO: accuracy change +0.016 ± 0.058. LoRA: accuracy change +0.617 ± 0.073.
- **Reading.** Neither editor transfers to Gemma: their edits are valid but lower accuracy on average, while ordinary LoRA training on the same examples works well. The edits are also far too large: their norm is hundreds to millions of times the norm of the edited weights, against about 0.4 with Qwen.
- **Cause (checked on CPU, 2026-12-10).** In 79 of 80 Gemma episodes (and 158 of 160 Qwen episodes), the editor sets the size of its edit from the norm of the layer output, a step copied from the scripted demonstrations. In Qwen this norm is small (0.7 to 16 across layers). In Gemma the layer output is the residual stream, which grows to 300 to 9,600, while the `down_proj` inputs and weights have about the same scale as in Qwen. On layer 19 of the first meta-test task, the residual norm is 7,990 but the `down_proj` output norm is only 4.3. The same edit direction gave these held-out results:

| Edit size taken from | Factor | Held-out loss | Accuracy |
|---|---|---|---|
| No edit | n/a | 7.75 | 0.33 |
| Residual norm (the editor's choice) | 0.25 / 1 / 4 | 17.6 / 17.6 / 17.6 | 0.00 |
| `down_proj` output norm | 0.25 | 4.53 | 0.37 |
| `down_proj` output norm | 1 | 5.58 | 0.40 |
| `down_proj` output norm | 4 | 15.58 | 0.03 |

  The editor's edits are therefore about 1,900 times too strong for Gemma. Their effect is saturated, which is why the editor's own search over factors 0.25 to 4 always returned the same support loss. The editors learned a recipe whose scale rule holds only for Qwen. This is one task and one layer, so it shows the mechanism, not its size across all tasks.

## 2026-12-09: Meta-Test Comparison [evaluation/comparison.json]

- **Setup.** The first 20 tasks of `clinc150_meta_test`, which were never seen in training. Each editor ran 4 episodes per task with the target Qwen3.5-0.8B. The reference trains a rank-8 LoRA on all 24 `down_proj` layers on the few-shot examples only, with the learning rate and number of steps chosen on 20 meta-train tasks (learning rate 1e-4, 200 steps). Accuracy change counts an invalid edit as 0. The ± values are 95% intervals over tasks.

| Method | Accuracy change | Best of 4 | Valid edits | Reward > 0 | Reward of valid edits | Matrices edited | Relative norm |
|---|---|---|---|---|---|---|---|
| Warm-up editor | +0.370 ± 0.065 | +0.514 ± 0.056 | 90.0% | 83.8% | 0.44 ± 0.10 | 1 | 0.39 |
| GRPO editor | +0.369 ± 0.066 | +0.484 ± 0.064 | 98.8% | 86.3% | 0.21 ± 0.35 | 1 | 0.40 |
| Few-shot LoRA | +0.441 ± 0.067 | +0.441 ± 0.067 | 100% | 30.0% | −0.37 ± 0.34 | 24 | 0.01 |

- **Paired differences against the warm-up editor.** GRPO: accuracy change −0.001 ± 0.060, best of 4 −0.030 ± 0.035. LoRA: accuracy change +0.070 ± 0.069, best of 4 −0.073 ± 0.065. None of these differences is clearly different from zero.
- **Reading.** GRPO raised the share of valid edits from 90.0% to 98.8% but did not raise accuracy. Its mean reward fell because a few edits were very harmful (lowest reward −4.84). The LoRA reference has a slightly higher mean accuracy change, but its held-out loss usually rises (reward > 0 in only 30% of tasks), so it reaches correct greedy answers while becoming overconfident on wrong ones. The best of four editor episodes beats LoRA on average.
- **Search note.** The settings with the lowest held-out loss (learning rate 3e-3) lowered accuracy by 0.25, so the reference is chosen by accuracy change instead [reference_lora/search_summary.json].

## 2026-12-09: Kernel Lockdown

Not a result, but it changes the conditions for every later result. The kernel now refuses system commands, file access, network access and hidden Python attributes (see [kernel/README.md](../kernel/README.md)). All 4,309 parsable cells from the GRPO run still pass the new check. During GRPO, one episode (step 30) used `open` and `exec` to write files; such cells now fail. Results from before this date were produced without the lockdown.

## 2026-12-06: GRPO Training [grpo/train.jsonl, grpo/episodes.jsonl]

- **Setup.** 60 steps, 2 tasks per step, 8 episodes per task, learning rate 1e-5, KL weight 0.04, rewards clipped to ±1.15. Started from the warm-up adapter, which was also the KL reference.
- **Time.** 8.9 hours of training (about 9 minutes per step), from 2026-12-05 to 2026-12-06. The process stopped twice without an error (after steps 33 and 53) and was resumed from the last checkpoint. The replayed steps gave the same rewards, so resuming is exact.
- **Totals.** 960 episodes, 948 valid (98.8%). All 12 failures were episodes without an edit. 3 of 120 groups were skipped because all their rewards were equal.
- **Mean per step.** Reward 0.45 (range −0.62 to 0.91), accuracy change of valid edits +0.45 (range +0.03 to +0.75), KL 0.0035 (maximum 0.009).

| Steps | Reward | Accuracy change | KL | Valid |
|---|---|---|---|---|
| 1–10 | 0.38 | +0.41 | 0.0009 | 99.4% |
| 11–20 | 0.53 | +0.48 | 0.0022 | 100% |
| 21–30 | 0.53 | +0.50 | 0.0048 | 98.8% |
| 31–40 | 0.51 | +0.47 | 0.0051 | 96.9% |
| 41–50 | 0.31 | +0.38 | 0.0045 | 99.4% |
| 51–60 | 0.44 | +0.44 | 0.0034 | 99.4% |

- **Reading.** The reward rose over the first 20 steps and then stayed flat. Each step uses new tasks of different difficulty, so these numbers are noisy. Whether GRPO improved on the warm-up editor is decided by the fixed meta-test evaluation, not by these numbers.

## 2026-12-05: Warm-up Check [baseline/check_warmup_summary.json]

- The editor after the warm-up, on meta-train task 0, 8 episodes.
- 8 of 8 valid edits, every episode ended with `final_edit`, 4 tool calls per episode.
- Accuracy change +0.39. Reward of valid edits: mean 0.03, median 0.18, 75% positive.
- 164 seconds per group of 8, compared with 1,352 seconds for the untrained editor.

## 2026-12-05: Supervised Warm-up [warmup/warmup_report.json]

- 356 training and 40 validation demonstrations (at most 2 per task with reward above 0.2, split by task).
- Validation loss 0.997 before and 0.0099 after one epoch. Training took 35 minutes.

## 2026-12-05: Scripted Demonstrations [warmup/demos_summary.json, warmup/demos_layers14to21_summary.json]

- **First run.** 20 tasks, layers 4 to 22. Only layers 16 and later helped clearly (accuracy change about +0.5 at layer 16, below +0.06 at layers 4 to 13).
- **Main run.** 200 tasks, layers 14 to 21, 1,600 episodes. 100% valid, 90.2% with positive reward, accuracy change +0.40 on average and +0.56 for the best episode of each task. Layers 15 to 18 were the best (accuracy change about +0.41 to +0.47).

## 2026-12-05: Untrained Editor [baseline/untrained.jsonl, baseline/check_prompt_summary.json]

- 8 episodes on meta-train task 0 with the first prompt, then 8 more with the improved prompt (16 in total).
- No valid edit in any episode. Episodes ended by reaching the step limit or the token limit.
- About 22 minutes per group of 8.
- This result is the reason the supervised warm-up was added before GRPO.
