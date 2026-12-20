# Experiment Program

The first round of runs is complete: supervised warm-up, GRPO, and evaluation on CLINC150, TREC, AG News and Gemma 3 1B (see [results/history.md](../../../../results/history.md)). This page sets out the experiments that test the project's claims. Each claim is stated as a hypothesis, together with the result that would count against it. Results are reported whichever way they come out.

## Current Evidence

| Claim | Evidence so far | Status |
|---|---|---|
| The editor learns to produce valid edits | Valid edits rose from 0% (untrained) to 93–98% for the GRPO editor on 50 tasks per set | Supported |
| Its edits improve the target on unseen tasks | ΔAcc +0.42 (CLINC150), +0.21 (TREC), +0.05 (AG News) on 50 tasks per set; the untrained editor gains nothing | Supported |
| H1: the editor beats the recipe with a fixed rule | With 4 edits per task chosen by few-shot loss on both sides, level with the recipe on CLINC150 (−0.012 ± 0.040) and TREC (−0.003 ± 0.022), below it on AG News (−0.039 ± 0.032), where the editor can fail on quoting and the recipe cannot. The Phase A gap came mostly from the recipe's larger number of edits | Not supported |
| H2: editing is competitive with in-context learning | ICL level with the GRPO editor on CLINC150, below it on TREC, slightly above it on AG News. On Gemma, ICL reached +0.55 in Phase A against +0.33 for the retrained editor, but on different task sets; ICL on the Gemma test tasks has not been run | Mixed |
| H3: GRPO improves on the warm-up editor | First training run: ΔAcc higher on CLINC150 (+0.044 ± 0.037) and TREC (+0.040 ± 0.020), level on AG News. Second run, with the corrected scale rule: level on Qwen (+0.019 ± 0.031) and Gemma (+0.018 ± 0.029). Level in both runs once the best of 4 episodes is chosen by few-shot loss | Not consistent across runs |
| H5, H5b: the editor transfers to an unseen model family | With the old scale rule the editor loses accuracy on Gemma (−0.07), because its edits are about 1,900 times too strong there. With the scale taken from the `down_proj` output, the recipe on Gemma rises from −0.03 to +0.34, and the retrained editor reaches +0.33 on 50 Gemma test tasks without any training on Gemma, at no cost on Qwen (+0.015 ± 0.043 against the old editor). The correction was made by hand in the recipe; the editor did not learn it | Supported after a hand-made correction |

The Phase A numbers are in the 2026-12-15 entry, the Phase B numbers in the 2026-12-19 entry, and the Phase C numbers in the 2026-12-18 and 2026-12-20 entries of [results/history.md](../../../../results/history.md). The Phase B and Phase C intervals are 95% normal intervals. The paired bootstrap and Holm correction in the statistical rules are not implemented yet, so the AG News differences, which lie close to the edge of their intervals, may not hold after correction.

### First Behaviour Analysis

`scripts/analyze_episodes.py` compares the code of valid editor episodes with the scripted recipe used for the warm-up demonstrations. The numbers are in the 2026-12-14 behaviour analysis entry of [results/history.md](../../../../results/history.md). In short:
- In 88% to 99% of valid episodes, every code line comes from the recipe (the demonstrations themselves score 100%).
- What varies is the layer and the scale factor. GRPO concentrated the layer choice on layers 17 to 19 and the factor on 0.25.

The editors therefore apply the recipe and tune two of its choices. They do not yet write new editing procedures. The main open question is whether this is better than the recipe with a simple, fixed rule for the same two choices.

## Hypotheses

| # | Hypothesis | Test | Result that refutes it |
|---|---|---|---|
| H1 | The trained editor improves held-out accuracy on unseen tasks beyond what the recipe alone achieves | GRPO editor vs the scripted recipe with the layer chosen by support loss | Paired ΔAcc difference ≤ 0, or its interval includes 0 |
| H2 | Editing weights is competitive with showing the examples in the prompt | Editor vs in-context learning (ICL) on the target | ICL is higher and the interval excludes 0 |
| H3 | GRPO adds to imitation learning | GRPO vs warm-up editor, paired | ΔAcc difference interval includes 0 on all sets |
| H4 | The method transfers to other task families | Editor ΔAcc on TREC and AG News vs no edit and the LoRA references | ΔAcc interval includes 0 |
| H5 | The editor adapts to an unseen model family | Editor on Gemma 3 1B without retraining | ΔAcc ≤ 0 (currently refuted) |
| H5b | Transfer fails because of the scale rule, not because the procedure is wrong | Scripted recipe on Gemma with the rule corrected; editor retrained with the corrected rule | No gain on Gemma after the correction |
| H6 | Editor edits are more local than LoRA | Change in loss on unrelated text and unrelated tasks after each edit | Editor changes unrelated behaviour as much as LoRA or more |
| H7 | The editor goes beyond its training template | Share of new code and new procedures in episodes | No growth beyond the noise floor |

## Statistical Rules

- **Primary metric:** ΔAcc on the held-out examples, averaged over the 4 episodes of a task, with invalid episodes counted as 0. Best of 4 is secondary.
- **Pairing:** all comparisons are paired by task on the same fixed tasks.
- **Phase A:** 20 tasks per set, 95% normal intervals over tasks. Phase A results guide the design and are not final.
- **From Phase B on:** 50 tasks per set, paired bootstrap intervals (10,000 resamples), and Holm correction over the comparisons listed in the hypotheses table. A difference counts only if its corrected interval excludes 0.
- **Seed:** 42 everywhere, as in the rest of the project. Additional training seeds for Phase E are an open point: they need the user's explicit approval.

## Phases

### Phase A: Missing Baselines

| Experiment | Purpose | Script |
|---|---|---|
| Scripted recipe, all 8 layers (14–21) | Recipe alone. Its mean is a random layer. Its "best" is the best of 8 layers, so it is not comparable with the editors' best of 4 and is not used in best-of comparisons | `scripts/make_demos.py --task-set` |
| Scripted recipe, layer chosen by lowest support loss | Recipe with a simple fixed rule (H1) | `scripts/select_by_support.py` |
| In-context learning | Prompting baseline, no weight change (H2) | `scripts/icl_baseline.py` |
| LoRA on layer 18 only, rank 8 | Same edit budget as the editor (1 matrix) | `scripts/reference_lora.py --config configs/reference_lora_layer18.yaml` |
| Untrained editor | Required floor | `scripts/baseline_rollouts.py` without an adapter |
| Behaviour analysis | H7 | `scripts/analyze_episodes.py` (done) |

Sets: the first 20 tasks of CLINC150 meta-test, TREC and AG News with Qwen3.5-0.8B, and CLINC150 meta-test with Gemma 3 1B (ICL and scripted recipe only). Layer 18 is the layer the GRPO editor chose most often. Its learning rate and number of steps are searched again on the 20 meta-train tasks, because the search for 24 layers does not apply to one.

Two cautions for reading Phase A:
- **AG News.** The scripted recipe writes the examples with Python's `repr`, so it cannot hit the quoting errors that made the warm-up editor fail on AG News texts with apostrophes. On AG News, H1 therefore measures robustness to quoting as well as editing skill.
- **ICL.** On the first CLINC150 task, a CPU check of ICL raised accuracy from 0.33 to 0.60. H2 may well come out against the editor.

All runs are in `scripts/run_phase_a.ps1`. It retries a step that fails, restarts a step that saves nothing for 45 minutes, and resumes from the last saved task. The comparisons without the untrained editor run before the untrained editor, so a problem with it cannot block them. Comparisons are written to `results/analysis/phase_a_*.json`.

### Phase B: Statistical Strength

- Run every method of Phase A on 50 tasks per set (`clinc150_test`, `trec_test`, `ag_news_test`). The untrained editor and Gemma are left out: the first is a settled floor and costs about 13 hours per 20 tasks, and the second is the subject of Phase C.
- Add two comparisons with an equal edit budget of 4 edits per task, both chosen by the lowest few-shot loss:
  - the scripted recipe on layers 14, 16, 18 and 20 only (`select_by_support.py --layers`);
  - the editor's own 4 episodes (`select_by_support.py` on the editor file).
- Replace the normal intervals with paired bootstrap intervals and Holm correction.

All runs are in `scripts/run_phase_b.ps1`, which works like the Phase A runner and also accepts `-From "<step name>"`. On TREC and AG News it copies the 20 Phase A tasks into `results/evaluation/phase_b/` and runs only the 30 new ones. CLINC150 uses the separate `clinc150_test` split, so all 50 tasks are new. Comparisons are written to `results/analysis/phase_b_*.json`.

### Phase C: Weight-Space Awareness (H5, H5b)

1. Scripted recipe on Gemma with the scale taken from the `down_proj` output norm instead of the layer output norm.
2. If the corrected recipe works, regenerate the demonstrations with it, repeat the warm-up and a short GRPO run, and evaluate on Qwen and Gemma.

### Phase D: Locality of Edits (H6)

For each edit, measure the target's loss on a fixed set of general text and its accuracy on unrelated tasks, before and after the edit, for the editor and both LoRA references.

### Phase E: Training Variants and Seeds (H3)

- Two more seeds of the warm-up and GRPO runs, for the comparisons that matter after Phases A to D.
- Each tested alone:
  - a reward based on accuracy;
  - longer GRPO;
  - larger groups;
  - giving the examples to the editor as a variable, which removes quoting errors.

## Order and Cost

| Phase | GPU time (estimate) | Decides |
|---|---|---|
| A | About 6 hours without the untrained editor, plus up to 3 to 9 hours for it (its episodes usually run to the step or token limit) | How the main claim is worded (H1, H2) |
| B | 2 to 3 nights | Whether the differences are real |
| C | 3 to 4 nights | H5, H5b |
| D | 1 night | H6 |
| E | 1 to 2 weeks | H3 |
