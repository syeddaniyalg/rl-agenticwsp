# Project status: rl-agenticwsp

Status date: 2026-12-27. Built from the repository only (configs, code, `results/`, `artifacts/`, git log). Every number has a source path. "UNKNOWN" or "NOT FOUND" means it was looked for and not found, with the place searched.

Conventions used in all tables:
- **ΔAcc** (`accuracy_change`): held-out accuracy of the edited target minus the base target's accuracy, averaged over sessions, then over tasks. An invalid session counts as 0 (`scripts/compare_methods.py`, `accuracy_change`).
- **±** is a normal 95% interval over tasks, 1.96·sd/√n (`compare_methods.py`, `mean_interval`).
- **Paired comparisons:** "Holm p" is a paired bootstrap p-value (10,000 resamples) with Holm correction at α = 0.05. Brackets give the 95% bootstrap interval of the paired difference. Phase A and Phase B files predate the bootstrap and store only mean ± interval.
- **Best** in a column is in **bold**.

---

## 1. Overview

**Goal.** Train a language model (the *editor*) to edit the weights of a smaller model (the *target*) so that the target learns a new classification task from a few examples. The editor does not see gradients. It writes Python code cells in a sandboxed kernel that can inspect the target, read activations and apply low-rank weight edits. It is trained first by imitation of scripted demonstrations, then by GRPO reinforcement learning.

**Models** (`configs/models.yaml`, `configs/kernel*.yaml`):

| Role | Model | Notes |
|---|---|---|
| Editor | Qwen3.5-9B | 4-bit NF4, LoRA r=16, alpha 32, all linear layers |
| Target | Qwen3.5-0.8B | 24 layers, main target |
| Transfer target | Gemma 3 1B | 26 layers; the editor is not trained on it |

**Task** (`configs/tasks.yaml`):
- Each task has K classes (K from 3 to 6; AG News K=4, TREC K=6). Each class is renamed to a random 3-letter code.
- Each class has 2 few-shot (support) examples and 10 held-out examples.
- The edit must make the target output the right code.

**Datasets and task sets:**
- **CLINC150**, split by domain into meta-train (6 domains), meta-test (2) and test (2).
- Task sets: `clinc150_meta_test` (20 tasks), `clinc150_test` (50), and the out-of-domain sets `trec_test` (50) and `ag_news_test` (50).

**Deliverables:**
- Trained editors (warm-up and GRPO adapters).
- Comparisons with in-context learning (ICL), few-shot LoRA and the scripted recipe.
- Locality (side-effect) measurements.
- A results log in `results/history.md`.

The report source is NOT FOUND: no `.tex` or `.ipynb` file exists in the repo.

## 2. Repository map

| Path | Purpose |
|---|---|
| `kernel/` | Sandboxed target server. The API is `inspect_model`, `read_weights`, `get_activations`, `token_ids`, `run_target`, `evaluate_support`, `apply_edit(name,u,v)` (rank ≤ 8, mlp `down_proj` only), `reset_target` and `final_edit`. Adapters are in `kernel/targets/` (Qwen35, Gemma3). |
| `agent/` | Episode loop, prompt and reply parsing (`rollout_settings`, `parse_reply`, `Trajectory`) |
| `editor/` | Editor loading (NF4, LoRA) and log-probability computation |
| `demos/policy.py` | Scripted edit recipe used to make demonstrations |
| `training/sft.py` | Supervised warm-up on demonstrations |
| `training/grpo.py` | GRPO loss, rewards and advantages |
| `training/reference_lora.py` | Few-shot LoRA baseline |
| `data/` | Dataset download and task building (CLINC150, TREC, AG News) |
| `scripts/` | Entry points (below) and PowerShell/shell runners `run_phase_*.ps1/.sh` (helper `run_steps.ps1`: up to 5 attempts and a 45-minute stall check) |
| `configs/` | YAML configs (all reproduced in the Appendix) |
| `results/evaluation/` | Per-task session records (`*.jsonl`, 215 files) |
| `results/analysis/` | Comparison JSONs per phase |
| `results/history.md` | Chronological human-written log of every phase |
| `artifacts/` (gitignored) | Adapters, training logs (`artifacts/runs/*/logs/train.jsonl`), runner logs (`artifacts/runs/*.log`) |
| `notes/` | Proposal summary, experiment plan, handoff notes |

Main entry points in `scripts/`:
- `make_demos.py`: scripted recipe and demonstrations;
- `warmup.py`: SFT warm-up;
- `train_grpo.py`;
- `baseline_rollouts.py`: editor sessions on a task set (`--adapter` loads the warm-up or GRPO adapter; with no adapter it runs the untrained editor);
- `icl_baseline.py`, `reference_lora.py`, `analyze_episodes.py`;
- `select_by_support.py`;
- `compare_methods.py`, `locality.py`, `compare_locality.py`.

`README.md` exists but is empty (0 bytes).

## 3. Method details

**Episode** (`configs/agent.yaml`, `configs/kernel.yaml`):
- At most 12 tool calls (`run_python`), a token cap of 8192, 1536 tokens per turn, temperature 1.0.
- Cell timeout 60 s, output limit 2000 characters.
- The kernel is locked down: no `os`, no file access, no `exec` (since 2026-12-10).

**Edit.** A rank-8 update W ← W + u·vᵀ on mlp `down_proj` matrices. `relative_norm` is the edit's norm relative to the weight norm.

**Reward** (`training/grpo.py`, `session_reward`, `group_rewards`):
- Loss reward (default): `base_loss − edited_loss` on the task's held-out examples (`kernel/server.py`, `score_session`), clipped to ±1.15 in training. An invalid episode gets −1.15.
- Accuracy reward (Phase I, `configs/grpo_accuracy.yaml`): `held-out accuracy − base accuracy`, clipped to ±1.0. An invalid episode gets −1.

**GRPO loss** (`training/grpo.py`, `trajectory_loss`):
- A = (R − mean(R)) / (std(R) + 1e-6) within each group of 8 sessions. Groups with std = 0 are skipped.
- ratio = exp(logp − logp.detach()), which is always 1 because there is one on-policy update per batch.
- surrogate = min(ratio·A, clip(ratio, 1 ± 0.2)·A).
- kl = exp(ref − cur) − (ref − cur) − 1, where the reference policy is the warm-up adapter.
- loss = −Σ((surrogate − β·kl)·mask) / Σmask, with β = 0.04.
- Settings: lr 1e-5, max_grad_norm 1.0, 2 tasks per step, 60 steps (120 in E2).

**Warm-up / SFT** (`training/sft.py`):
- `demo_loss` = −mean log-probability of the masked editor tokens.
- AdamW, lr 1e-4, 5% warm-up then linear decay, gradient accumulation 4, 1 epoch, gradient clip 1.0.
- `select_demos` keeps demos with reward ≥ 0.2, at most 2 per task. 10% of tasks go to validation.

**Scripted recipe** (`demos/policy.py`):
- u = the code tokens' embedding rows minus their mean, normalized.
- v = class-mean offsets of the MLP input with the center projected out, scaled.
- Size rule:
  - Old rule: the layer-output norm.
  - New rule (`SCALES["down_proj_output"]`, since Phase C): the `down_proj` output norm.
- A factor search over [0.25, 0.5, 1, 2, 4] picks the factor by support loss.
- Demos are made on layers 14 to 21.

**Baselines:**
- ICL (`scripts/icl_baseline.py`): the few-shot examples go in the prompt.
- LoRA (`training/reference_lora.py`):
  - rank-8 factors on `down_proj`, on all layers (24 Qwen, 26 Gemma) or on layer 18 only;
  - Adam, full batch on the support loss;
  - the learning rate and number of steps were chosen on 20 meta-train tasks. Chosen values: Qwen all layers lr 1e-4 for 200 steps; layer 18 lr 3e-4 for 100 steps; Gemma lr 3e-4 for 200 steps.

**Selection** (`select_by_support.py`):
- Methods named `*_select` keep, out of a task's 4 sessions, the valid session with the lowest support loss. This uses no held-out data.
- `best_accuracy_change` is the maximum over sessions. It uses held-out labels, so it is an oracle and is not a deployable method.
- `success_rate` is the fraction of sessions that are valid and have reward > 0.

**Locality** (`scripts/locality.py`):
- General text: the loss change on 64 AG News texts of 128 tokens.
- Unrelated tasks: the accuracy and loss change on 8 `trec_test` tasks.
- Editor edits are rebuilt by replaying the saved code, and LoRA is retrained.
- `--shrink s` multiplies u by s.
- Only tasks whose edit replays validly in every compared run are kept (hence 45 or 48 tasks for Gemma).

## 4. Run log (sorted by date)

Training runs.
- "Mean over steps" is the mean of the per-step values in `train.jsonl`.
- "Best step" is the step with the highest training reward. All GRPO runs peak at step 30 (reward) and step 20 (ΔAcc). This is probably due to the tasks drawn at those steps, so it is not a model-selection signal (not verified).
- Every GRPO run uses lr 1e-5, β .04, group 8, 2 tasks/step, clip .2, reward clip 1.15, and its reference policy is the matching warm-up adapter.
- Every warm-up run uses lr 1e-4, accumulation 4, 1 epoch, demos from layers 14 to 21, and factors [0.25, 0.5, 1, 2, 4] (Appendix 10.1).

| Date | Run id | Method | Settings | Data | Mean over steps / result | Best step | Status | Log |
|---|---|---|---|---|---|---|---|---|
| ≤12-06 | old-rule demos | scripted recipe, layer-output size rule | seed 42 | meta-train | 1,600 episodes, valid 1.0, positive .9019, ΔAcc .3955, best per task .5639 | n/a | done | `artifacts/warmup/demos_layers14to21.jsonl` |
| ≤12-06 | `warmup` | SFT on old-rule demos | seed 42 | 356 train / 40 val | val loss .9969 → .0099, 34.7 min | n/a | done | `artifacts/warmup/adapter/warmup_report.json` |
| 12-06 | `grpo` | GRPO, loss reward, 60 steps | seed 42 | meta-train | reward .450, valid .9875, ΔAcc .4465, KL max .009, 8.92 h | 30 (.9077) | done; log has 66 rows (steps repeated after a resume) | `artifacts/runs/grpo/logs/train.jsonl`, `grpo_console.log` |
| 12-10 | LoRA search | lr and steps grid | see §3 | 20 meta-train tasks | Qwen all layers lr 1e-4, 200 steps; Gemma lr 3e-4, 200 steps | n/a | done | `gemma.log` (Gemma); Qwen search log NOT FOUND |
| 12-14 | layer-18 LoRA search | lr and steps grid | see §3 | 20 meta-train tasks | lr 3e-4, 100 steps | n/a | done | `phase_a.log` |
| 12-19/20 | `down_proj` demos | recipe, new size rule | seed 42 | meta-train | positive .9819, ΔAcc .4259, best per task .5713 | n/a | done | `artifacts/warmup_down_proj/demos_layers14to21.jsonl`, `phase_c_pc.log` |
| 12-20 | `warmup_down_proj` | SFT | seed 42 | 358 / 40 | val loss .9685 → .0096, 35.0 min | n/a | done | `artifacts/warmup_down_proj/adapter/warmup_report.json` |
| 12-20 | `grpo_down_proj` | GRPO, loss reward, 60 steps | seed 42 | meta-train | reward .5184, valid .9792, ΔAcc .4595, KL max .0447, 8.81 h | 30 (1.0552) | done after 3 crashes | `artifacts/runs/grpo_down_proj/logs/train.jsonl` |
| 12-22 | `warmup_down_proj_seed43` | SFT | seed 43 | 358 / 40 | .9831 → .0091, 32.2 min | n/a | done | `artifacts/warmup_down_proj_seed43/adapter/warmup_report.json` |
| 12-22 | `grpo_down_proj_seed43` | GRPO, 60 steps | seed 43 | meta-train | reward .4982, valid .9656, ΔAcc .4648, KL max .1657, 9.74 h | 30 (.9542) | done after 1 crash | `artifacts/runs/grpo_down_proj_seed43/logs/train.jsonl` |
| 12-22 | `warmup_down_proj_seed44` | SFT | seed 44 | 358 / 40 | .9796 → .0097, 34.2 min | n/a | done | `artifacts/warmup_down_proj_seed44/adapter/warmup_report.json` |
| 12-23 | `grpo_down_proj_seed44` | GRPO, 60 steps | seed 44 | meta-train | reward .486, valid .9604, ΔAcc .4573, KL max .0484, 10.16 h | 30 (.9665) | done after 6 crashes | `artifacts/runs/grpo_down_proj_seed44/logs/train.jsonl` |
| 12-24 | `grpo_down_proj_120` | GRPO, continued from `grpo_down_proj` (run folder copied, `scripts/run_phase_e2.ps1`) to 120 steps | seed 42 | meta-train | steps 1 to 60 = `grpo_down_proj` (reward .5184); steps 61 to 120 reward .5723; all 120: valid .9719, ΔAcc .4534; 18.83 h logged in total (about 10 h new) | 30 (1.0552) | done after 4 crashes | `artifacts/runs/grpo_down_proj_120/logs/train.jsonl` |
| 12-27 | `grpo_accuracy` | GRPO, accuracy reward, reward clip 1.0, 60 steps | seed 42 | meta-train | reward .4232, valid .9729, ΔAcc .462, KL max .0284, skipped 2/120 groups, 9.65 h | 20 (.7359) | done after 3 crashes | `artifacts/runs/grpo_accuracy/logs/train.jsonl` |

Evaluation phases. Each editor gets 4 sessions per task. Logs are in `artifacts/runs/`.

| Date | Phase | What | Tasks | Headline | Status | Output |
|---|---|---|---|---|---|---|
| 12-09/10 | first eval | old editor on CLINC meta-test | 20 | GRPO .3693, warm-up .3704, LoRA-24 .4407 | done (superseded by A) | `results/evaluation/comparison.json` |
| 12-10 | Gemma transfer | old editor on Gemma | 20 | GRPO −.0702, LoRA .5312 | done; old size rule broken on Gemma | `results/evaluation/gemma_comparison.json`, `gemma.log` |
| 12-11/14 | generalization | old editor on TREC and AG News | 20 each | TREC GRPO .2015; AG News .0531 | done | `results/evaluation/{trec,ag_news}_comparison.json`, `generalization.log` |
| 12-14/15 | A | all baselines plus the untrained editor | 20 × 4 sets | see §5.7 | done | `results/analysis/phase_a_*.json`, `phase_a.log` |
| 12-16/19 | B | the same on 50 tasks, plus equal-budget selection | 50 × 3 | see §5 | done | `phase_b_*.json`, `phase_b.log` |
| 12-17/18 | C scale | old against new size rule (recipe) | 20 | Gemma −.0265 → .3391 | done (second machine) | `phase_c_{qwen,gemma}_scale.json`; console output `phase_c.out`, `phase_c_qwen.out` (repo root) |
| 12-20/21 | C editor | retrained `down_proj` editor, Qwen and Gemma | 50 | Qwen GRPO .4335, Gemma .3300 | done | `phase_c_*_editor.json`, `phase_c_gemma_baselines*.json`, `phase_c_pc.log` |
| 12-21 | D Qwen | locality | 50 | see §5 | done | `phase_d_locality.json`, `phase_d.log` |
| 12-23 | D Gemma | locality | 48 | see §5 | done (second machine) | `phase_d_gemma_locality.json` |
| 12-22/24 | E | seeds 43 and 44, Qwen and Gemma | 50 | see §5 | done | `phase_e_*.json`, `phase_e.log` |
| 12-24 | E2 | 120 against 60 GRPO steps | 50 | .4275 against .4335, p .83 | done | `phase_e_qwen_grpo120.json`, `phase_e2.log` |
| 12-24/26 | D seeds | locality across seeds | 50 (Qwen), 45 (Gemma) | seeds n.s. | done | `phase_d_locality_seeds.json`, `phase_d_gemma_locality_seeds.json` |
| 12-25/26 | F | `down_proj` editors on TREC and AG News | 50 each | see §5 | done | `phase_f_{trec,ag_news}.json`, `phase_f.log` |
| 12-26 | G | recipe edit-size sweep | 50 | see §5 | done | `phase_g_{sweep,locality}.json`, `phase_g.log` |
| 12-27 | H Qwen | editor edits at half size | 50 | see §5 | done | `phase_h_locality.json`, `phase_h.log` |
| 12-27 | H Gemma | the same on Gemma | 48 | see §5 | done (second machine) | `phase_h_gemma_locality.json` |
| 12-27 | I | accuracy-reward editor | 50 | .4212 against .4335, p .68 | done | `phase_i_accuracy_reward.json`, `phase_i.log` |
| 12-27 | H2 Qwen | shrink 0.75 and 0.25 | 50 | see §5 | done | `phase_h2_shrinks*.json`, `phase_h2.log` |
| 12-27 | H2 Gemma | shrink 0.75 and 0.25 on Gemma | 50 (48 against LoRA) | see §5.5 | done (18:50 to 20:25, no failures) | `phase_h2_gemma_shrinks*.json`, `phase_h2_gemma.log` |

Count: 14 training entries and 19 evaluation phases, 33 entries in total, plus one smoke run (`artifacts/runs/phase_d_smoke/`).

## 5. Results

All results below use the Qwen target on the 50 `clinc150_test` tasks unless stated otherwise.

### 5.1 Main comparison, Qwen target, CLINC (ΔAcc)

| Method | ΔAcc | Valid | Source |
|---|---|---|---|
| ICL | .4731 ± .0416 | 1.00 | `phase_b_clinc.json` |
| LoRA, all 24 layers | .4962 ± .0352 | 1.00 | same |
| LoRA, layer 18 | **.5138 ± .0315** | 1.00 | same |
| Scripted recipe, all layers | .3854 ± .0323 | 1.00 | same |
| Scripted recipe, support-selected | .5046 ± .0345 | 1.00 | same |
| Old warm-up / old GRPO | .3744 / .4185 | .965 / .975 | same |
| Old GRPO, select | .4733 ± .0386 | 1.00 | same |
| Warm-up (`down_proj`) | .4145 ± .0341 | .96 | `phase_c_qwen_editor.json` |
| GRPO (`down_proj`) | .4335 ± .0379 | .965 | same |
| GRPO (`down_proj`), select | .4880 ± .0358 | 1.00 | same |
| GRPO, 120 steps, select | .4968 ± .0365 | 1.00 | `phase_e_qwen_grpo120.json` |
| GRPO, accuracy reward, select | .4928 ± .0373 | 1.00 | `phase_i_accuracy_reward.json` |
| Untrained editor (20 meta-test tasks) | −.0019 | .025 | `phase_a_clinc.json` |

Paired comparisons with GRPO (`down_proj`), from `phase_c_qwen_editor.json`, `phase_e_qwen_seed42.json` and `phase_i_accuracy_reward.json`:
- **Warm-up:** −.0191, Holm p .2052 (n.s.).
- **Selection:** +.0545, Holm p .0006.
- **Accuracy reward (Phase I):** −.0124 against loss reward, p .68 (n.s.).
- **120 steps (Phase E2):** −.0060 against 60 steps, p .83 (n.s.).

### 5.2 Gemma 3 1B transfer (50 CLINC test tasks, `phase_c_gemma_baselines.json`)

| Method | ΔAcc |
|---|---|
| ICL | .5133 ± .0367 |
| LoRA, all layers | **.5303 ± .0398** |
| Scripted recipe, select | .4406 ± .0372 |
| Warm-up / GRPO | .3115 / .3300 |
| GRPO select / warm-up select | .4024 / .3999 |

- Compared with GRPO select (`phase_c_gemma_baselines_equal_budget.json`), ICL is +.1109 (Holm p .0004) and LoRA is +.1279 (p .0004).
- The scripted recipe is +.0382 against GRPO select, Holm p .0972 (`phase_c_gemma_equal_budget.json`).

### 5.3 Out-of-domain tasks (50 tasks each, `phase_f_trec.json`, `phase_f_ag_news.json`)

| Method | TREC ΔAcc | AG News ΔAcc |
|---|---|---|
| GRPO (`down_proj`) | .1703 (valid .775) | .0801 (valid .795) |
| Warm-up (`down_proj`) | .1747 | .0631 |
| GRPO (`down_proj`), select | .2547 | .1395 |
| Old GRPO | .2137 (valid .93) | .0464 (valid .94) |
| Old GRPO, select | .2637 | .0890 |
| Scripted, select | .2663 | **.1415** |
| Scripted, select over 4 layers | **.2670** | .1280 |
| ICL | .1583 | .0770 |
| LoRA, 24 layers | .1977 | .0965 |
| LoRA, layer 18 | .2203 | .1075 |

- **TREC:** the old GRPO beats the new one by +.0434 (Holm p .0032).
- **AG News:** the new GRPO beats the old one (the old one is −.0337, Holm p .0300).

### 5.4 Ablations

**Size rule** (recipe, 20 tasks, `phase_c_*_scale.json`):

| Target | Old rule (layer output) | New rule (`down_proj` output) |
|---|---|---|
| Qwen | .3664 | .3830 |
| Gemma | −.0265 (relative norm 688.6) | .3391 (relative norm .265) |

**Recipe edit-size sweep** (Phase G, 50 tasks, `phase_g_sweep.json`, `phase_g_locality.json`). The last four columns are changes, so lower harm is better.

| Factor | ΔAcc | General loss | Unrelated acc | Unrelated loss |
|---|---|---|---|---|
| 0.25 | .3254 | **.0248** | **−.0075** | **.0337** |
| 0.5 | .4506 | .0966 | −.0196 | .1583 |
| 1.0 | **.5030** | .2449 | −.0788 | .7559 |
| 2.0 | .3914 | .3401 | −.0958 | 1.4875 |
| 4.0 | .0201 | .9202 | −.1683 | 6.5982 |

**Reward type** (Phase I): loss reward .4335, accuracy reward .4212, p .68. **Steps** (Phase E2): 60 steps .4335, 120 steps .4275, p .83.

### 5.5 Locality

**Qwen target, 50 tasks** (`phase_d_locality.json`, `phase_h_locality.json`, `phase_h2_shrinks_vs_lora.json`):

| Method | ΔAcc | General loss | Unrelated acc | Unrelated loss | Relative norm |
|---|---|---|---|---|---|
| GRPO editor, full | .4880 | .1807 | −.0761 | .8233 | .40 |
| Shrink 0.75 | .4637 | .0925 | −.0476 | .4249 | .30 |
| Shrink 0.5 | .3991 | .0375 | −.0205 | .1622 | .20 |
| Shrink 0.25 | .2629 | **.0087** | **−.0030** | **.0327** | .10 |
| Old GRPO | .4733 | .2032 | −.0506 | .7033 | |
| Scripted, select | .5046 | .1841 | −.0757 | .9257 | |
| Recipe, half size | .4506 | .0966 | −.0196 | .1583 | |
| LoRA, 24 layers | .4962 | .0095 | −.0241 | 3.7291 | |
| LoRA, layer 18 | **.5138** | .0281 | −.0183 | 2.4045 | |

Relative norm for the shrinks is the editor's .40 times s (from the history notes, not re-computed).

Paired comparisons with LoRA layer 18 (Holm p):
- **Full editor:** worse on general text (+.1526) and unrelated accuracy (−.0577), better on unrelated loss (−1.58); all p .003.
- **Shrink 0.5:** ties on general text (p .26) and unrelated accuracy (p .63), better on unrelated loss (p .003).
- **Shrink 0.25:** better on all three, p .003.

**Gemma target, 48 tasks** (`phase_d_gemma_locality.json`, `phase_h_gemma_locality.json`, `phase_h2_gemma_shrinks_vs_lora.json`):

| Method | ΔAcc | General loss | Unrelated acc | Unrelated loss | Relative norm (50 tasks) |
|---|---|---|---|---|---|
| GRPO editor, full | .4074 | .2146 | −.0750 | 2.4423 | .18 |
| Shrink 0.75 | .3811 | .1276 | −.0545 | 1.5820 | .13 |
| Shrink 0.5 (half) | .3082 | .0577 | −.0336 | .7968 | .09 |
| Shrink 0.25 | .1770 | .0162 | **−.0130** | .2139 | .04 |
| Scripted, select | .4410 | .2516 | −.0733 | 1.1491 | |
| LoRA, all layers | **.5479** | **−.0162** | −.0447 | **−1.7380** | |

The relative norms come from `results/evaluation/phase_h/gemma_grpo_down_proj_*_summary.json` (50 tasks). The full-size value is the GRPO select value in `phase_c_gemma_editor.json`.

Compared with the full edit (50 tasks, `phase_h2_gemma_shrinks.json`), every smaller size is less harmful on all three measures (Holm p .002).

Compared with LoRA on all layers (Holm p):
- **Full editor:** worse on all three measures, p .002.
- **Shrink 0.75 and 0.5:** worse on general text and unrelated loss (p .002). Unrelated accuracy is n.s. (p .32).
- **Shrink 0.25:** better on unrelated accuracy (+.032, p .002), but still worse on general text (+.032) and unrelated loss (+1.95), both p .002.

No layer-18 LoRA was run on Gemma, so the Qwen and Gemma comparisons use different LoRA variants.

### 5.6 Seeds (mean ± sample std over seeds 42, 43, 44; 50 tasks; `phase_e_{qwen,gemma}_seed{42,43,44}.json`)

| Method | Qwen ΔAcc | Gemma ΔAcc |
|---|---|---|
| Warm-up | .3971 ± .0186 | .3052 ± .0084 |
| GRPO | .4265 ± .0082 | .3287 ± .0043 |
| Warm-up, select | .4848 ± .0076 | **.4051 ± .0146** |
| GRPO, select | **.4964 ± .0091** | .3841 ± .0160 |

GRPO is significantly better than warm-up for Qwen seeds 43 and 44 (Holm p .042 and .047) but not for seed 42 (p .21). For Gemma, only seed 43 is significant (p .021).

Seed locality (`phase_d_locality_seeds.json`, `phase_d_gemma_locality_seeds.json`):
- Qwen: all Holm p = 1.0 between seeds.
- Gemma: n.s.; the smallest is seed 44 unrelated accuracy, Holm p .079.

### 5.7 Phase A baselines (20 tasks per set, `results/analysis/phase_a_*.json`; old editor and old size rule)

| Method | CLINC meta-test | TREC | AG News | Gemma (CLINC) |
|---|---|---|---|---|
| Untrained editor | −.0019 | −.0025 | −.0031 | n/a |
| Warm-up | .3704 | .1658 | .0369 | −.0860 |
| GRPO | .3693 | .2015 | .0531 | −.0702 |
| Scripted, all layers | .3664 | .1978 | .0708 | −.0265 |
| Scripted, select | .4804 | **.2425** | **.1613** | .1345 |
| ICL | **.4973** | .1608 | .0638 | **.5517** |
| LoRA, 24 or 26 layers | .4407 | .1992 | .1138 | .5312 |
| LoRA, layer 18 | .4970 | .2225 | .1338 | n/a |

### 5.8 Editor behaviour (`results/analysis/episode_behaviour_down_proj.json`, 200 sessions each = 50 tasks × 4)

| Editor | Valid | Valid sessions fully on the recipe template | Mean share of new lines |
|---|---|---|---|
| Qwen GRPO seeds 42 / 43 | 193 / 194 | .974 / .964 | .003 / .003 |
| Qwen GRPO seed 44 | 191 | **.000** | **.120** |
| Qwen GRPO 120 steps | 190 | .953 | .003 |
| Qwen warm-up seeds 42 / 43 / 44 | 192 / 179 / 185 | .964 / .983 / .978 | ≤ .003 |
| Gemma GRPO seeds 42 / 43 / 44 | 190 / 195 / 194 | .974 / .954 / .000 | .002 / .003 / .120 |
| Gemma warm-up seeds 42 / 43 / 44 | 189 / 186 / 185 | .942 / .995 / .989 | ≤ .003 |

- The seed-44 GRPO editor adds about 12% new lines to every valid session. Its ΔAcc is not different from the other seeds (§5.6). What the new lines are was not inspected.
- The old editors (`episode_behaviour.json`) are 88% to 99% on template.

## 6. Key findings

1. **The trained editor matches its scripted recipe but does not beat it.**
   - On Qwen CLINC, GRPO select reaches .488 to .506, against the recipe's .505. It is above ICL (.473) and below LoRA layer 18 (.514).
   - On TREC and AG News, GRPO select (.255, .140) is above both LoRAs and ICL, but this comparison has no stored paired test.
   - On Gemma it trails ICL and LoRA (§5.1 to §5.3).
2. **Most of the gain comes from imitation, not from RL.**
   - GRPO beats warm-up by about +.02 to +.04 in raw ΔAcc, and the difference is significant in only 2 of 3 Qwen seeds.
   - After support selection the means are similar. This was not tested directly. On Gemma, warm-up select is higher for seeds 43 and 44 (§5.6).
   - About 95% or more of valid editor sessions follow the recipe template line for line (§5.7).
3. **Support-loss selection helps every editor without using held-out data.** It adds about +.04 (Gemma seed 43 GRPO) to +.13 (Gemma seed 43 warm-up) over raw sessions (§5.1, §5.6).
4. **The size rule was the key fix for transfer.** The old rule produced huge edits on Gemma (relative norm about 690) and a negative ΔAcc. The `down_proj` rule fixed this (§5.4). On Gemma the editor still trails ICL and LoRA by .11 to .13 (§5.2).
5. **Longer training and the accuracy reward did not help.** 120 steps and the accuracy reward are both n.s. against the 60-step loss-reward editor (§5.4).
6. **Out of domain, the gains are small.** On AG News every method is under .15. The new editors also lose validity on TREC and AG News (about 78% valid against 93% for the old editor) (§5.3).
7. **Edit size trades accuracy against side effects in a smooth way, on both targets.**
   - Shrinking the editor's edits reduces harm faster than it reduces accuracy. At 0.75 size the editor keeps 94 to 95% of its gain on both targets.
   - On Qwen, at 0.5 size the editor ties LoRA layer 18 on general text and unrelated accuracy, and at 0.25 it is more local on all three measures.
   - On Gemma, even at 0.25 the editor stays less local than LoRA on general text and unrelated loss (§5.5).
8. **The two methods leave different side effects.**
   - On Qwen, LoRA hurts unrelated-task loss much more (2.4 to 3.7) but hurts general text less.
   - On Gemma, LoRA is more local than the full-size editor on all three measures. Against the half-size editor, unrelated accuracy is n.s. (§5.5).

## 7. Changes since the earlier state

The earlier summary is `OVERVIEW.md` (gitignored, dated 2026-12-24). It covered results up to Phase E, with Phase E2 still running. Its "what is left" section is now out of date.

Commits since then, all on branch `local-training-momin`:
- `9d6aeaa` 12-24: Phase E Gemma seed 44 and E2 results.
- `6a60d71` 12-25: OVERVIEW.md is gitignored.
- `081a089`, `a9eed60`, `49d6245` 12-25: seed locality.
- `1d05e2e` 12-25: Gemma ICL/LoRA comparisons per seed, behaviour analysis, Phase F runner.
- `3b564cb`, `e324fb1`, `d3394dc`, `1537e09` 12-26: Phase F, Gemma seed 44 locality, Phase G.
- `36f4902` 12-27: the `--shrink` option for locality, and the Phase H runners.
- `16cd2de`, `48a2da6` 12-27: Phase H results for Qwen and Gemma.
- `b35246e` 12-27: Phase I accuracy reward (new `reward` setting in `training/grpo.py`, `configs/grpo_accuracy.yaml`) and Phase H2.
- Uncommitted:
  - `scripts/run_phase_h2_gemma.ps1`;
  - the Phase H2 Gemma results and their `results/history.md` entry;
  - `PROJECT_STATUS.md`, `DEVIATIONS.md` and a `.gitignore` line for the proposal PDF.

Code changes in this period:
- `make_demos.py --factors`;
- `locality.py --shrink`;
- `GrpoSettings.reward`, where the default `"loss"` keeps the earlier behaviour.

None of these change earlier results.

Bugs fixed earlier (git log):
- **12-09/10:** kernel lockdown and resumable checkpoints (`13cd73c`). `results/history.md` (entry "2026-12-09: Kernel Lockdown") says the following.
  - All 4,309 parsable cells of the first GRPO run pass the new check.
  - One episode (step 30) used `open` and `exec` to write files.
  - Earlier results (the old `grpo` run and its first evaluation) were made without the lockdown. Every run from the `down_proj` editor onward came after it.
- **12-18:** "fix factor_rank on MPS" (`db244ae`, the same commit as the Phase C scale results). It affects only the second machine (Apple MPS). Whether any earlier result was affected is UNKNOWN: there is no history entry, and the commit diff was not inspected in detail.
- **12-21:** corrected size rule (`1b6b79c`, Phase C). The editor and old-rule recipe rows for Gemma from before 12-21 (`gemma_comparison.json`, `phase_a_gemma.json`) used the broken rule and are superseded. The ICL and LoRA rows in those files and the new-rule rows of `phase_c_gemma_scale.json` are not affected. The old Qwen editor (Phases A and B) is kept as the "old" comparison.
- **12-22:** bootstrap and Holm correction added (`7197caf`). Phase A and B files have no p-values.

## 8. Open issues and gaps

- **Running:** nothing. Phase H2 on Gemma finished at 20:25 on 12-27.
- **Missing documents:**
  - no report `.tex`;
  - `README.md` is empty (this breaks the project's nested-README rule);
  - `OVERVIEW.md` is out of date;
  - the experiment plan's evidence table in `notes/` does not yet include Phases F to I (not re-checked line by line).
- **Crash causes not recorded.** Training and evaluation steps exited with code 1 many times: GRPO seed 44 six times, E2 four times, Phase I four times, Phase C three times, and the Phase B clinc GRPO evaluation ten times within one minute on 12-16. Each run resumed from its checkpoint and finished. No traceback was saved in `artifacts/runs/*.log` (0 matches for "Traceback", including `grpo_console.log`). The 12 tracebacks in `phase_c_qwen.out` are all `KeyboardInterrupt` (manual stops). One Gemma LoRA evaluation exited with −1073741510 = 0xC000013A, which is the Windows exit code for Ctrl+C or a closed console (general Windows knowledge, not verified in the repo).
- **Missing logs.** The Phase C scale console output exists in the repo root (`phase_c.out`, `phase_c_qwen.out`). Runner logs for D Gemma, D Gemma seeds and H Gemma (second machine) are NOT FOUND in `artifacts/runs/` or the repo root. Only their result files are in the repo.
- **No backup.** Adapters exist only in `artifacts/` (gitignored) on one machine.
- **No experiment tracker.** No wandb or tensorboard logs (searched `artifacts/`).
- **Coverage gaps:**
  - the untrained editor was evaluated only on 20 tasks (Phase A), not on the 50-task sets;
  - there are only 3 seeds.
- **Suspicious or notable numbers:**
  - The old-rule Gemma relative norms are 898 and 3.79 million (`phase_a_gemma.json`). These came from the broken rule and should not be reported.
  - LoRA unrelated loss is +2.4 to +3.7 on Qwen but −1.74 on Gemma. The reason is not investigated.
  - GRPO seed 43 has a KL max of .1657, about 4 times the other runs.
  - The GRPO importance ratio is always 1, so the clip never acts. This is by design (a single update per batch), but it should be stated in the report.
- **TODOs from history:**
  - update the plan's evidence table;
  - back up the adapters.

## 9. Viva questions

1. **Why GRPO instead of PPO?**
   GRPO needs no value network. The advantage is the reward normalized within a group of 8 sessions on the same task, which suits a 9B editor on a 16 GB GPU.

2. **Why is the importance ratio always 1?**
   Each batch gets a single on-policy gradient step, so the current and old policies are the same at update time. The clip is present but inactive, and the update reduces to a policy gradient with a KL penalty.

3. **What does the KL term regularize against?**
   The warm-up adapter. This keeps the RL policy close to the imitation policy. The KL max stayed under .05 in most runs and reached .17 for seed 43.

4. **Why a supervised warm-up first?**
   The untrained editor produces valid edits in only 2.5% of sessions (Phase A). Without demonstrations, almost every group has the same −1.15 reward, so the advantage is zero and nothing is learned.

5. **Did RL add anything over imitation?**
   A little: about +.02 to +.04 raw ΔAcc, significant in 2 of 3 Qwen seeds. After support selection the means are similar (not tested directly), and about 95% of sessions still follow the recipe template.

6. **What is support selection, and is it fair?**
   It keeps the session with the lowest loss on the few-shot examples and uses no held-out labels. It is fair because ICL and LoRA also use only the support set. `best_accuracy_change` is the oracle that is not fair.

7. **Why is the editor worse than LoRA on accuracy?**
   On CLINC, LoRA optimizes the support loss directly with gradients for 100 to 200 steps. The editor must find a rank-8 edit in 12 tool calls without gradients and matches the recipe it imitates. On TREC and AG News the selected editor is above LoRA, but no paired test is stored.

8. **What was the size-rule bug?**
   The recipe scaled edits by the norm of the whole layer output. On Gemma, which has a large residual norm, this gave edits about 700 times the weight norm. Scaling by the `down_proj` output norm fixed it (Gemma ΔAcc from −.03 to .34).

9. **How is locality measured?**
   Three measures: the loss change on 64 general AG News texts, and the accuracy and loss change on 8 unrelated TREC tasks. Edits are rebuilt by replaying the saved code.

10. **What do the shrink results show?**
    Smaller edits lose accuracy slowly and side effects quickly. On Qwen, at 0.25 size the editor keeps .26 ΔAcc and is more local than LoRA layer 18 on all three measures. On Gemma, at 0.25 it keeps .17 and beats LoRA only on unrelated accuracy.

11. **Why did the accuracy reward not help?**
    A likely reason (not tested): accuracy over 10 held-out examples per class is coarse and gives more ties within a group, while the loss reward is smoother. The difference was n.s. (p .68).

12. **Why not train longer?**
    The 120-step run continues the 60-step run. Its mean training reward rose from .518 (steps 1 to 60) to .572 (steps 61 to 120), but test ΔAcc did not change (p .83). This suggests a plateau or mild overfitting to meta-train tasks.

13. **Why does performance drop on AG News?**
    AG News texts are long news articles and the base target is weak on them. Every method, LoRA included, gains less than .15.

14. **How are the multiple comparisons handled?**
    With a paired bootstrap over tasks (10,000 resamples) and Holm correction within each comparison file, at α = .05.

15. **Is one seed enough?**
    No. Phase E added seeds 43 and 44. The GRPO ΔAcc std across seeds is .008 (Qwen) and .004 (Gemma), and seed locality differences are n.s.

16. **What does "valid" mean?**
    The session left at least one edit and the edited held-out loss is finite (`kernel/server.py`, `score_session`). `apply_edit` enforces rank ≤ 8 and `down_proj` only. An invalid session counts as ΔAcc 0 and gets reward −1.15 in training.

17. **Why only `down_proj` and rank 8?**
    This keeps the action space small and the edits comparable with the rank-8 LoRA baseline.

18. **What is the main limitation?**
    The editor imitates a hand-written recipe and RL barely improves on it. It never beats the support-selected recipe. On CLINC it trails LoRA layer 18, and on Gemma it trails ICL and LoRA.

19. **What would you do next?**
    Use more varied demonstrations so that RL has room to improve, rewards that include locality, and more GRPO updates per batch so that the clip becomes active.

20. **Does the editor transfer to an unseen architecture?**
    Partly. On Gemma it reaches .33 raw and .40 selected, without any Gemma training. ICL and LoRA reach .51 to .53.

## 10. Appendix

### 10.1 Configuration files (verbatim)

`configs/data.yaml`

```yaml
root: artifacts/data
sources:
  - clinc150
  - ag_news
  - trec
```

`configs/models.yaml`

```yaml
root: artifacts/models
models:
  qwen3.5-0.8b:
    repo_id: Qwen/Qwen3.5-0.8B
    revision: 2fc06364715b967f1860aea9cf38778875588b17
    role: target
    settings:
      device: cuda:1
      dtype: float32
      fallback_dtype: float16
      thinking: false
      tied_embeddings: true
      editable_weights: mlp_down
      edit_rank: 8
  qwen3.5-9b:
    repo_id: Qwen/Qwen3.5-9B
    revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
    role: editor
    settings:
      device: cuda:0
      quantization: nf4
      double_quant: true
      compute_dtype: bfloat16
      thinking: false
      lora_rank: 16
      lora_alpha: 32
      lora_dropout: 0.0
      lora_targets: all-linear
      offload_embedding: true
      gradient_checkpointing: true
  gemma-3-1b:
    repo_id: google/gemma-3-1b-it
    revision: dcc83ea841ab6100d6b47a070329e1ba4cf78752
    role: target
    settings:
      dtype: float32
      thinking: false
      editable_weights: mlp_down
      edit_rank: 8
```

`configs/tasks.yaml`

```yaml
data_root: artifacts/data
output_root: artifacts/tasks
shots: 2
held_out: 10
code_length: 3
splits:
  clinc150:
    meta_train: 6
    meta_test: 2
    test: 2
meta_train:
  name: clinc150_meta_train
  source: clinc150
  split: meta_train
  k_set: [3, 4, 5, 6]
task_sets:
  - name: clinc150_meta_test
    source: clinc150
    split: meta_test
    k_set: [3, 4, 5, 6]
    size: 20
  - name: clinc150_test
    source: clinc150
    split: test
    k_set: [3, 4, 5, 6]
    size: 50
  - name: ag_news_test
    source: ag_news
    split: test
    k_set: [4]
    size: 50
  - name: trec_test
    source: trec
    split: test
    k_set: [6]
    size: 50
```

`configs/agent.yaml`

```yaml
editor: qwen3.5-9b
models_config: configs/models.yaml
kernel_config: configs/kernel.yaml
device: cuda:0
max_steps: 12
token_cap: 8192
turn_tokens: 1536
min_turn_tokens: 256
temperature: 1.0
max_batch_tokens: 32768
```

`configs/agent_gemma.yaml`

```yaml
editor: qwen3.5-9b
models_config: configs/models.yaml
kernel_config: configs/kernel_gemma.yaml
device: cuda:0
max_steps: 12
token_cap: 8192
turn_tokens: 1536
min_turn_tokens: 256
temperature: 1.0
max_batch_tokens: 32768
```

`configs/kernel.yaml`

```yaml
model: qwen3.5-0.8b
models_config: configs/models.yaml
device: auto
dtype: null
host: 127.0.0.1
port: 6000
authkey_env: WSP_KERNEL_KEY
cell_timeout: 60
output_limit: 2000
answer_tokens: 8
batch_size: 32
sandbox_threads: 2
```

`configs/kernel_gemma.yaml`

```yaml
model: gemma-3-1b
models_config: configs/models.yaml
device: auto
dtype: null
host: 127.0.0.1
port: 6000
authkey_env: WSP_KERNEL_KEY
cell_timeout: 60
output_limit: 2000
answer_tokens: 8
batch_size: 32
sandbox_threads: 2
```

`configs/warmup.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
task_stream: clinc150_warmup
demos: artifacts/warmup/demos_layers14to21.jsonl
layers: [14, 15, 16, 17, 18, 19, 20, 21]
factors: [0.25, 0.5, 1.0, 2.0, 4.0]
min_reward: 0.2
demos_per_task: 2
validation_fraction: 0.1
learning_rate: 1.0e-4
warmup_fraction: 0.05
accumulation: 4
epochs: 1
max_grad_norm: 1.0
adapter: artifacts/warmup/adapter
checkpoint: artifacts/warmup/checkpoint
checkpoint_every: 10
```

`configs/warmup_down_proj.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
task_stream: clinc150_warmup
demos: artifacts/warmup_down_proj/demos_layers14to21.jsonl
layers: [14, 15, 16, 17, 18, 19, 20, 21]
factors: [0.25, 0.5, 1.0, 2.0, 4.0]
min_reward: 0.2
demos_per_task: 2
validation_fraction: 0.1
learning_rate: 1.0e-4
warmup_fraction: 0.05
accumulation: 4
epochs: 1
max_grad_norm: 1.0
adapter: artifacts/warmup_down_proj/adapter
checkpoint: artifacts/warmup_down_proj/checkpoint
checkpoint_every: 10
```

`configs/warmup_down_proj_seed43.yaml`

```yaml
seed: 43
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
task_stream: clinc150_warmup
demos: artifacts/warmup_down_proj/demos_layers14to21.jsonl
layers: [14, 15, 16, 17, 18, 19, 20, 21]
factors: [0.25, 0.5, 1.0, 2.0, 4.0]
min_reward: 0.2
demos_per_task: 2
validation_fraction: 0.1
learning_rate: 1.0e-4
warmup_fraction: 0.05
accumulation: 4
epochs: 1
max_grad_norm: 1.0
adapter: artifacts/warmup_down_proj_seed43/adapter
checkpoint: artifacts/warmup_down_proj_seed43/checkpoint
checkpoint_every: 10
```

`configs/warmup_down_proj_seed44.yaml`

```yaml
seed: 44
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
task_stream: clinc150_warmup
demos: artifacts/warmup_down_proj/demos_layers14to21.jsonl
layers: [14, 15, 16, 17, 18, 19, 20, 21]
factors: [0.25, 0.5, 1.0, 2.0, 4.0]
min_reward: 0.2
demos_per_task: 2
validation_fraction: 0.1
learning_rate: 1.0e-4
warmup_fraction: 0.05
accumulation: 4
epochs: 1
max_grad_norm: 1.0
adapter: artifacts/warmup_down_proj_seed44/adapter
checkpoint: artifacts/warmup_down_proj_seed44/checkpoint
checkpoint_every: 10
```

`configs/grpo.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup/adapter
run_dir: artifacts/runs/grpo
steps: 60
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward_clip: 1.15
```

`configs/grpo_down_proj.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup_down_proj/adapter
run_dir: artifacts/runs/grpo_down_proj
steps: 60
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward_clip: 1.15
```

`configs/grpo_down_proj_seed43.yaml`

```yaml
seed: 43
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup_down_proj_seed43/adapter
run_dir: artifacts/runs/grpo_down_proj_seed43
steps: 60
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward_clip: 1.15
```

`configs/grpo_down_proj_seed44.yaml`

```yaml
seed: 44
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup_down_proj_seed44/adapter
run_dir: artifacts/runs/grpo_down_proj_seed44
steps: 60
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward_clip: 1.15
```

`configs/grpo_down_proj_120.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup_down_proj/adapter
run_dir: artifacts/runs/grpo_down_proj_120
steps: 120
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward_clip: 1.15
```

`configs/grpo_accuracy.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
reference_adapter: artifacts/warmup_down_proj/adapter
run_dir: artifacts/runs/grpo_accuracy
steps: 60
checkpoint_every: 1
group_size: 8
tasks_per_step: 2
learning_rate: 1.0e-5
max_grad_norm: 1.0
beta: 0.04
clip: 0.2
epsilon: 1.0e-6
reward: accuracy
reward_clip: 1.0
```

`configs/reference_lora.yaml`

```yaml
kernel_config: configs/kernel.yaml
tasks_config: configs/tasks.yaml
search_tasks: 20
learning_rates: [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3]
checkpoints: [10, 25, 50, 100, 200]
search_output: results/reference_lora/search.jsonl
```

`configs/reference_lora_layer18.yaml`

```yaml
kernel_config: configs/kernel.yaml
tasks_config: configs/tasks.yaml
search_tasks: 20
learning_rates: [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3]
checkpoints: [10, 25, 50, 100, 200]
search_output: results/reference_lora_layer18/search.jsonl
layers: [18]
```

`configs/reference_lora_gemma.yaml`

```yaml
kernel_config: configs/kernel_gemma.yaml
tasks_config: configs/tasks.yaml
search_tasks: 20
learning_rates: [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3]
checkpoints: [10, 25, 50, 100, 200]
search_output: results/reference_lora_gemma/search.jsonl
```

`configs/locality.yaml`

```yaml
kernel_config: configs/kernel.yaml
tasks_config: configs/tasks.yaml
task_set: clinc150_test
general_source: ag_news
general_texts: 64
general_tokens: 128
unrelated_set: trec_test
unrelated_tasks: 8
loss_tolerance: 0.01
methods:
  grpo_down_proj:
    records: results/evaluation/phase_c/qwen50_grpo_down_proj_select.jsonl
  grpo_down_proj_seed43:
    records: results/evaluation/phase_e/qwen50_grpo_seed43_select.jsonl
  grpo_down_proj_seed44:
    records: results/evaluation/phase_e/qwen50_grpo_seed44_select.jsonl
  grpo:
    records: results/evaluation/phase_b/clinc_grpo_select.jsonl
  scripted_select:
    records: results/evaluation/phase_b/clinc_scripted_select.jsonl
  lora_24:
    records: results/evaluation/phase_b/clinc_reference_lora.jsonl
    lora_config: configs/reference_lora.yaml
  lora_layer18:
    records: results/evaluation/phase_b/clinc_reference_lora_layer18.jsonl
    lora_config: configs/reference_lora_layer18.yaml
```

`configs/locality_gemma.yaml`

```yaml
kernel_config: configs/kernel_gemma.yaml
tasks_config: configs/tasks.yaml
task_set: clinc150_test
general_source: ag_news
general_texts: 64
general_tokens: 128
unrelated_set: trec_test
unrelated_tasks: 8
loss_tolerance: 0.01
methods:
  grpo_down_proj:
    records: results/evaluation/phase_c/gemma50_grpo_down_proj_select.jsonl
  grpo_down_proj_seed43:
    records: results/evaluation/phase_e/gemma50_grpo_seed43_select.jsonl
  grpo_down_proj_seed44:
    records: results/evaluation/phase_e/gemma50_grpo_seed44_select.jsonl
  scripted_select:
    records: results/evaluation/phase_c/gemma50_scripted_down_proj_output_select.jsonl
  lora_all:
    records: results/evaluation/phase_c/gemma50_reference_lora.jsonl
    lora_config: configs/reference_lora_gemma.yaml
```

`configs/locality_sweep.yaml`

```yaml
kernel_config: configs/kernel.yaml
tasks_config: configs/tasks.yaml
task_set: clinc150_test
general_source: ag_news
general_texts: 64
general_tokens: 128
unrelated_set: trec_test
unrelated_tasks: 8
loss_tolerance: 0.01
methods:
  factor_0.25:
    records: results/evaluation/phase_g/recipe_0.25_select.jsonl
  factor_0.5:
    records: results/evaluation/phase_g/recipe_0.5_select.jsonl
  factor_1.0:
    records: results/evaluation/phase_g/recipe_1.0_select.jsonl
  factor_2.0:
    records: results/evaluation/phase_g/recipe_2.0_select.jsonl
  factor_4.0:
    records: results/evaluation/phase_g/recipe_4.0_select.jsonl
```

`configs/sweep.yaml`

```yaml
agent_config: configs/agent.yaml
tasks_config: configs/tasks.yaml
task_stream: clinc150_warmup
demos: results/evaluation/phase_g/recipe.jsonl
layers: [14, 16, 18, 20]
factors: [0.25, 0.5, 1.0, 2.0, 4.0]
```

### 10.2 Warm-up reports (scalar fields, then the last 20 entries of `history`)

`artifacts/warmup/adapter/warmup_report.json`: `{"train": 356, "validation": 40, "validation_loss_before": 0.9969318573541366, "validation_loss_after": 0.009921915129988065, "minutes": 34.664489085}` (89 history entries)

```json
{"step": 70, "loss": 0.008662152104079723, "grad_norm": 0.07423151284456253, "learning_rate": 2.261904761904762e-05}
{"step": 71, "loss": 0.009081092313863337, "grad_norm": 0.06714168190956116, "learning_rate": 2.1428571428571428e-05}
{"step": 72, "loss": 0.012425240594893694, "grad_norm": 0.13101397454738617, "learning_rate": 2.023809523809524e-05}
{"step": 73, "loss": 0.008774983929470181, "grad_norm": 0.10682237893342972, "learning_rate": 1.9047619047619046e-05}
{"step": 74, "loss": 0.008882633643224835, "grad_norm": 0.06394902616739273, "learning_rate": 1.785714285714286e-05}
{"step": 75, "loss": 0.010144687257707119, "grad_norm": 0.3004595637321472, "learning_rate": 1.6666666666666667e-05}
{"step": 76, "loss": 0.011357029667124152, "grad_norm": 0.07809095084667206, "learning_rate": 1.5476190476190476e-05}
{"step": 77, "loss": 0.008984397049061954, "grad_norm": 0.07296013087034225, "learning_rate": 1.4285714285714285e-05}
{"step": 78, "loss": 0.007408488774672151, "grad_norm": 0.0819363072514534, "learning_rate": 1.3095238095238096e-05}
{"step": 79, "loss": 0.009137383662164211, "grad_norm": 0.055493973195552826, "learning_rate": 1.1904761904761905e-05}
{"step": 80, "loss": 0.008191835368052125, "grad_norm": 0.06522010266780853, "learning_rate": 1.0714285714285714e-05}
{"step": 81, "loss": 0.009763345122337341, "grad_norm": 0.09876995533704758, "learning_rate": 9.523809523809523e-06}
{"step": 82, "loss": 0.009372905362397432, "grad_norm": 0.08815280348062515, "learning_rate": 8.333333333333334e-06}
{"step": 83, "loss": 0.010669812560081482, "grad_norm": 0.08227576315402985, "learning_rate": 7.142857142857143e-06}
{"step": 84, "loss": 0.009145118528977036, "grad_norm": 0.09429062157869339, "learning_rate": 5.9523809523809525e-06}
{"step": 85, "loss": 0.010651302523911, "grad_norm": 0.1215958371758461, "learning_rate": 4.7619047619047615e-06}
{"step": 86, "loss": 0.01059607951901853, "grad_norm": 0.11642458289861679, "learning_rate": 3.5714285714285714e-06}
{"step": 87, "loss": 0.009893294656649232, "grad_norm": 0.06852208077907562, "learning_rate": 2.3809523809523808e-06}
{"step": 88, "loss": 0.009839224512688816, "grad_norm": 0.09096913784742355, "learning_rate": 1.1904761904761904e-06}
{"step": 89, "loss": 0.009414179949089885, "grad_norm": 0.08216560631990433, "learning_rate": 0.0}
```

`artifacts/warmup_down_proj/adapter/warmup_report.json`: `{"train": 358, "validation": 40, "validation_loss_before": 0.9684969684741314, "validation_loss_after": 0.009619222869248614, "minutes": 34.95078182333327}` (90 history entries)

```json
{"step": 71, "loss": 0.008697177865542471, "grad_norm": 0.0650443285703659, "learning_rate": 2.235294117647059e-05}
{"step": 72, "loss": 0.010142676997929811, "grad_norm": 0.079189732670784, "learning_rate": 2.1176470588235296e-05}
{"step": 73, "loss": 0.010112091433256865, "grad_norm": 0.08363529294729233, "learning_rate": 2e-05}
{"step": 74, "loss": 0.009630862507037818, "grad_norm": 0.0725884735584259, "learning_rate": 1.8823529411764708e-05}
{"step": 75, "loss": 0.009786252630874515, "grad_norm": 0.09327198565006256, "learning_rate": 1.7647058823529414e-05}
{"step": 76, "loss": 0.00847866723779589, "grad_norm": 0.059596966952085495, "learning_rate": 1.647058823529412e-05}
{"step": 77, "loss": 0.010059516178444028, "grad_norm": 0.07521600276231766, "learning_rate": 1.5294117647058826e-05}
{"step": 78, "loss": 0.009342202451080084, "grad_norm": 0.0802004337310791, "learning_rate": 1.411764705882353e-05}
{"step": 79, "loss": 0.008742952020838857, "grad_norm": 0.07271459698677063, "learning_rate": 1.2941176470588238e-05}
{"step": 80, "loss": 0.010323566617444158, "grad_norm": 0.08909865468740463, "learning_rate": 1.1764705882352942e-05}
{"step": 81, "loss": 0.009173788479529321, "grad_norm": 0.06779105216264725, "learning_rate": 1.0588235294117648e-05}
{"step": 82, "loss": 0.011360313277691603, "grad_norm": 0.08535929769277573, "learning_rate": 9.411764705882354e-06}
{"step": 83, "loss": 0.008507411112077534, "grad_norm": 0.07442081719636917, "learning_rate": 8.23529411764706e-06}
{"step": 84, "loss": 0.010572333354502916, "grad_norm": 0.07278824597597122, "learning_rate": 7.058823529411765e-06}
{"step": 85, "loss": 0.009160084533505142, "grad_norm": 0.07107258588075638, "learning_rate": 5.882352941176471e-06}
{"step": 86, "loss": 0.009721178794279695, "grad_norm": 0.09599200636148453, "learning_rate": 4.705882352941177e-06}
{"step": 87, "loss": 0.008890865254215896, "grad_norm": 0.05459309741854668, "learning_rate": 3.5294117647058825e-06}
{"step": 88, "loss": 0.007964881020598114, "grad_norm": 0.0792769119143486, "learning_rate": 2.3529411764705885e-06}
{"step": 89, "loss": 0.010218104114755988, "grad_norm": 0.08212584257125854, "learning_rate": 1.1764705882352942e-06}
{"step": 90, "loss": 0.008862034883350134, "grad_norm": 0.05936085432767868, "learning_rate": 0.0}
```

`artifacts/warmup_down_proj_seed43/adapter/warmup_report.json`: `{"train": 358, "validation": 40, "validation_loss_before": 0.9830903545014053, "validation_loss_after": 0.00914447137132082, "minutes": 32.221950294999985}` (90 history entries)

```json
{"step": 71, "loss": 0.009630423039197922, "grad_norm": 0.09865069389343262, "learning_rate": 2.235294117647059e-05}
{"step": 72, "loss": 0.009441508213058114, "grad_norm": 0.08193881064653397, "learning_rate": 2.1176470588235296e-05}
{"step": 73, "loss": 0.009709031088277698, "grad_norm": 0.06955883651971817, "learning_rate": 2e-05}
{"step": 74, "loss": 0.009697528323158622, "grad_norm": 0.1343986690044403, "learning_rate": 1.8823529411764708e-05}
{"step": 75, "loss": 0.00932112941518426, "grad_norm": 0.06426308304071426, "learning_rate": 1.7647058823529414e-05}
{"step": 76, "loss": 0.009616859490051866, "grad_norm": 0.08519696444272995, "learning_rate": 1.647058823529412e-05}
{"step": 77, "loss": 0.009209553711116314, "grad_norm": 0.07084530591964722, "learning_rate": 1.5294117647058826e-05}
{"step": 78, "loss": 0.009408708428964019, "grad_norm": 0.07810365408658981, "learning_rate": 1.411764705882353e-05}
{"step": 79, "loss": 0.009213526267558336, "grad_norm": 0.07073411345481873, "learning_rate": 1.2941176470588238e-05}
{"step": 80, "loss": 0.010582067770883441, "grad_norm": 0.08201758563518524, "learning_rate": 1.1764705882352942e-05}
{"step": 81, "loss": 0.008417383302003145, "grad_norm": 0.06023186817765236, "learning_rate": 1.0588235294117648e-05}
{"step": 82, "loss": 0.010266893776133657, "grad_norm": 0.07750959694385529, "learning_rate": 9.411764705882354e-06}
{"step": 83, "loss": 0.008899064385332167, "grad_norm": 0.07150881737470627, "learning_rate": 8.23529411764706e-06}
{"step": 84, "loss": 0.009562796680256724, "grad_norm": 0.08503358066082001, "learning_rate": 7.058823529411765e-06}
{"step": 85, "loss": 0.009157792199403048, "grad_norm": 0.07690232247114182, "learning_rate": 5.882352941176471e-06}
{"step": 86, "loss": 0.009379034163430333, "grad_norm": 0.07658247649669647, "learning_rate": 4.705882352941177e-06}
{"step": 87, "loss": 0.009574738331139088, "grad_norm": 0.05108068883419037, "learning_rate": 3.5294117647058825e-06}
{"step": 88, "loss": 0.009326191153377295, "grad_norm": 0.07570744305849075, "learning_rate": 2.3529411764705885e-06}
{"step": 89, "loss": 0.01076703006401658, "grad_norm": 0.3128179609775543, "learning_rate": 1.1764705882352942e-06}
{"step": 90, "loss": 0.010933282785117626, "grad_norm": 0.09167742729187012, "learning_rate": 0.0}
```

`artifacts/warmup_down_proj_seed44/adapter/warmup_report.json`: `{"train": 358, "validation": 40, "validation_loss_before": 0.9795685440945151, "validation_loss_after": 0.009684861409658166, "minutes": 34.15271320000004}` (90 history entries)

```json
{"step": 71, "loss": 0.00985955004580319, "grad_norm": 0.07198318839073181, "learning_rate": 2.235294117647059e-05}
{"step": 72, "loss": 0.00893004285171628, "grad_norm": 0.055882785469293594, "learning_rate": 2.1176470588235296e-05}
{"step": 73, "loss": 0.011113963089883327, "grad_norm": 0.10988414287567139, "learning_rate": 2e-05}
{"step": 74, "loss": 0.011348597472533584, "grad_norm": 0.08664601296186447, "learning_rate": 1.8823529411764708e-05}
{"step": 75, "loss": 0.010342232184484601, "grad_norm": 0.08443327248096466, "learning_rate": 1.7647058823529414e-05}
{"step": 76, "loss": 0.010071316035464406, "grad_norm": 0.09287256002426147, "learning_rate": 1.647058823529412e-05}
{"step": 77, "loss": 0.01009036903269589, "grad_norm": 0.08589590340852737, "learning_rate": 1.5294117647058826e-05}
{"step": 78, "loss": 0.011726706521585584, "grad_norm": 0.09934284538030624, "learning_rate": 1.411764705882353e-05}
{"step": 79, "loss": 0.008758813608437777, "grad_norm": 0.06502438336610794, "learning_rate": 1.2941176470588238e-05}
{"step": 80, "loss": 0.009893950773403049, "grad_norm": 0.08629152923822403, "learning_rate": 1.1764705882352942e-05}
{"step": 81, "loss": 0.010162933263927698, "grad_norm": 0.10217195749282837, "learning_rate": 1.0588235294117648e-05}
{"step": 82, "loss": 0.009921693010255694, "grad_norm": 0.09619399905204773, "learning_rate": 9.411764705882354e-06}
{"step": 83, "loss": 0.010239529190585017, "grad_norm": 0.07786224037408829, "learning_rate": 8.23529411764706e-06}
{"step": 84, "loss": 0.009206910384818912, "grad_norm": 0.08719372004270554, "learning_rate": 7.058823529411765e-06}
{"step": 85, "loss": 0.009357096860185266, "grad_norm": 0.10115231573581696, "learning_rate": 5.882352941176471e-06}
{"step": 86, "loss": 0.009962915908545256, "grad_norm": 0.0951862558722496, "learning_rate": 4.705882352941177e-06}
{"step": 87, "loss": 0.009427416371181607, "grad_norm": 0.09152247756719589, "learning_rate": 3.5294117647058825e-06}
{"step": 88, "loss": 0.009545612963847816, "grad_norm": 0.0739135667681694, "learning_rate": 2.3529411764705885e-06}
{"step": 89, "loss": 0.009737720480188727, "grad_norm": 0.09831438213586807, "learning_rate": 1.1764705882352942e-06}
{"step": 90, "loss": 0.009189968928694725, "grad_norm": 0.057527828961610794, "learning_rate": 0.0}
```

### 10.3 Raw last 20 lines of each GRPO training log

`artifacts/runs/grpo/logs/train.jsonl` (66 rows)

```json
{"step": 44, "reward": 0.3909331635374111, "valid_rate": 1.0, "accuracy_change": 0.35083333333333333, "skipped_groups": 0, "loss": 0.00021374505013227463, "kl": 0.005343331053154543, "grad_norm": 0.04699112847447395, "seconds": 476.0412288000007}
{"step": 45, "reward": 0.21410590074956415, "valid_rate": 1.0, "accuracy_change": 0.3125, "skipped_groups": 0, "loss": 0.00018054887186735868, "kl": 0.004513597959885374, "grad_norm": 0.07335373014211655, "seconds": 429.4549924000021}
{"step": 46, "reward": 0.8017934352654266, "valid_rate": 1.0, "accuracy_change": 0.40989583333333335, "skipped_groups": 0, "loss": 0.00016114301979541779, "kl": 0.004029776551760733, "grad_norm": 0.07161048799753189, "seconds": 543.3170905000006}
{"step": 47, "reward": 0.3435693306952211, "valid_rate": 1.0, "accuracy_change": 0.44416666666666665, "skipped_groups": 0, "loss": 0.00014961324632167816, "kl": 0.003740176667633932, "grad_norm": 0.06274726986885071, "seconds": 571.9458646000057}
{"step": 48, "reward": 0.3828860174592773, "valid_rate": 1.0, "accuracy_change": 0.4346875, "skipped_groups": 0, "loss": 0.0001236465759575367, "kl": 0.0030912134898244403, "grad_norm": 0.06764821708202362, "seconds": 470.54841090000264}
{"step": 49, "reward": 0.29523580366900815, "valid_rate": 0.9375, "accuracy_change": 0.5800000000000001, "skipped_groups": 0, "loss": 0.0002647498622536659, "kl": 0.006618507148232311, "grad_norm": 0.2708941698074341, "seconds": 500.6310412000021}
{"step": 50, "reward": 0.5018085865079773, "valid_rate": 1.0, "accuracy_change": 0.5271875, "skipped_groups": 0, "loss": 0.00020602764561772346, "kl": 0.005150549048266839, "grad_norm": 0.10947137326002121, "seconds": 477.2286118999982}
{"step": 51, "reward": 0.34657896047477454, "valid_rate": 1.0, "accuracy_change": 0.521875, "skipped_groups": 0, "loss": 0.0001564393751323223, "kl": 0.0039101033107726835, "grad_norm": 0.05923548340797424, "seconds": 436.7362337000013}
{"step": 52, "reward": 0.6755424899783975, "valid_rate": 1.0, "accuracy_change": 0.38906250000000003, "skipped_groups": 0, "loss": 0.00010597892105579376, "kl": 0.0026495926431380212, "grad_norm": 0.06503120809793472, "seconds": 488.77679359999456}
{"step": 53, "reward": 0.22232794171043987, "valid_rate": 1.0, "accuracy_change": 0.30833333333333335, "skipped_groups": 0, "loss": 9.488733485341072e-05, "kl": 0.002372398190345848, "grad_norm": 0.1492893546819687, "seconds": 520.3551361999998}
{"step": 51, "reward": 0.34657896047477454, "valid_rate": 1.0, "accuracy_change": 0.521875, "skipped_groups": 0, "loss": 0.0001564393751323223, "kl": 0.0039101033107726835, "grad_norm": 0.05917730554938316, "seconds": 435.71527419999984}
{"step": 52, "reward": 0.6755424899783975, "valid_rate": 1.0, "accuracy_change": 0.38906250000000003, "skipped_groups": 0, "loss": 0.0001091277226805687, "kl": 0.0027281401853542775, "grad_norm": 0.06876902282238007, "seconds": 484.7450087999996}
{"step": 53, "reward": 0.22232794171043987, "valid_rate": 1.0, "accuracy_change": 0.30833333333333335, "skipped_groups": 0, "loss": 0.00011641299352049828, "kl": 0.002910468614572892, "grad_norm": 0.19342221319675446, "seconds": 490.9402135}
{"step": 54, "reward": 0.3072316175181186, "valid_rate": 0.9375, "accuracy_change": 0.528, "skipped_groups": 0, "loss": 0.00018451176583766937, "kl": 0.004612993470800575, "grad_norm": 0.3196777105331421, "seconds": 464.8561122000001}
{"step": 55, "reward": 0.47616040408999344, "valid_rate": 1.0, "accuracy_change": 0.375, "skipped_groups": 0, "loss": 0.00012123957276344299, "kl": 0.0030307750930660404, "grad_norm": 0.05584011971950531, "seconds": 438.4881266000002}
{"step": 56, "reward": 0.2770185355717937, "valid_rate": 1.0, "accuracy_change": 0.4583333333333333, "skipped_groups": 0, "loss": 0.0001146094873547554, "kl": 0.0028649423620663583, "grad_norm": 0.051609285175800323, "seconds": 409.3249694999995}
{"step": 57, "reward": 0.4715785529251056, "valid_rate": 1.0, "accuracy_change": 0.37604166666666666, "skipped_groups": 0, "loss": 0.00010753609240055084, "kl": 0.002688465880055446, "grad_norm": 0.07946666330099106, "seconds": 525.0292903999998}
{"step": 58, "reward": 0.8755185147828888, "valid_rate": 1.0, "accuracy_change": 0.4825, "skipped_groups": 0, "loss": 9.806174784898758e-05, "kl": 0.0024513814205420204, "grad_norm": 0.041897304356098175, "seconds": 478.6983992000005}
{"step": 59, "reward": -0.05644820219022219, "valid_rate": 0.9375, "accuracy_change": 0.38666666666666666, "skipped_groups": 0, "loss": 0.00020286254584789276, "kl": 0.0050716727346298285, "grad_norm": 0.2842752933502197, "seconds": 561.3710334999996}
{"step": 60, "reward": 0.8143628411822039, "valid_rate": 0.9375, "accuracy_change": 0.566, "skipped_groups": 0, "loss": 0.00016858428716659546, "kl": 0.0042147145213675685, "grad_norm": 0.15297594666481018, "seconds": 995.8593383999996}
```

`artifacts/runs/grpo_accuracy/logs/train.jsonl` (60 rows)

```json
{"step": 41, "reward": 0.2725, "valid_rate": 1.0, "accuracy_change": 0.2725, "skipped_groups": 0, "loss": 0.0003421478904783726, "kl": 0.008553956198738888, "grad_norm": 0.13955199718475342, "seconds": 460.7859871999826}
{"step": 42, "reward": 0.37583333333333335, "valid_rate": 0.9375, "accuracy_change": 0.4675555555555556, "skipped_groups": 0, "loss": 0.00033559277653694153, "kl": 0.008390005197725259, "grad_norm": 0.17200928926467896, "seconds": 903.6443356000236}
{"step": 43, "reward": 0.2497916666666667, "valid_rate": 1.0, "accuracy_change": 0.2497916666666667, "skipped_groups": 0, "loss": 0.00026465440168976784, "kl": 0.006616921702516265, "grad_norm": 0.09753157943487167, "seconds": 870.3398143000086}
{"step": 44, "reward": 0.41250000000000003, "valid_rate": 1.0, "accuracy_change": 0.41250000000000003, "skipped_groups": 0, "loss": 0.00020017661154270172, "kl": 0.005004572260077111, "grad_norm": 0.06395602971315384, "seconds": 444.24047099996824}
{"step": 45, "reward": 0.38125000000000003, "valid_rate": 1.0, "accuracy_change": 0.38125000000000003, "skipped_groups": 0, "loss": 0.00032043084502220154, "kl": 0.008011833517230116, "grad_norm": 0.06161384657025337, "seconds": 404.2263604000327}
{"step": 46, "reward": 0.43750000000000006, "valid_rate": 1.0, "accuracy_change": 0.43750000000000006, "skipped_groups": 0, "loss": 0.0011342084035277367, "kl": 0.028354797381325625, "grad_norm": 0.18214164674282074, "seconds": 511.51480860001175}
{"step": 47, "reward": 0.45708333333333334, "valid_rate": 1.0, "accuracy_change": 0.45708333333333334, "skipped_groups": 0, "loss": 0.0003343548160046339, "kl": 0.008358524384675547, "grad_norm": 0.0845019519329071, "seconds": 506.6876475000172}
{"step": 48, "reward": 0.35375, "valid_rate": 1.0, "accuracy_change": 0.35375, "skipped_groups": 0, "loss": 0.00035528838634490967, "kl": 0.008882350608473644, "grad_norm": 0.09341062605381012, "seconds": 432.5224297000095}
{"step": 49, "reward": 0.5625, "valid_rate": 1.0, "accuracy_change": 0.5625, "skipped_groups": 0, "loss": 0.0004759654402732849, "kl": 0.01189867347420659, "grad_norm": 0.18167424201965332, "seconds": 428.40801519999513}
{"step": 50, "reward": 0.5903125, "valid_rate": 1.0, "accuracy_change": 0.5903125, "skipped_groups": 0, "loss": 0.0005285199731588364, "kl": 0.013213006212026812, "grad_norm": 0.13172513246536255, "seconds": 492.57660359999863}
{"step": 51, "reward": 0.5546875, "valid_rate": 1.0, "accuracy_change": 0.5546875, "skipped_groups": 0, "loss": 0.0004229750484228134, "kl": 0.010574090527370572, "grad_norm": 0.09188320487737656, "seconds": 404.7514154999517}
{"step": 52, "reward": 0.45729166666666665, "valid_rate": 1.0, "accuracy_change": 0.45729166666666665, "skipped_groups": 0, "loss": 0.0004488155245780945, "kl": 0.011220627289731055, "grad_norm": 0.08791272342205048, "seconds": 446.32803579996107}
{"step": 53, "reward": 0.24791666666666667, "valid_rate": 0.9375, "accuracy_change": 0.33111111111111113, "skipped_groups": 0, "loss": 0.0007781144231557846, "kl": 0.019452683569397777, "grad_norm": 0.34870004653930664, "seconds": 663.5582522000186}
{"step": 54, "reward": 0.4753125, "valid_rate": 1.0, "accuracy_change": 0.4753125, "skipped_groups": 0, "loss": 0.0005438365042209625, "kl": 0.013596120901638642, "grad_norm": 0.20368027687072754, "seconds": 559.0690222000121}
{"step": 55, "reward": 0.27656250000000004, "valid_rate": 0.9375, "accuracy_change": 0.3616666666666667, "skipped_groups": 0, "loss": 0.0004926940891891718, "kl": 0.012317254266235977, "grad_norm": 0.2026684433221817, "seconds": 638.0233515999862}
{"step": 56, "reward": 0.48124999999999996, "valid_rate": 1.0, "accuracy_change": 0.48124999999999996, "skipped_groups": 0, "loss": 0.0005229348316788673, "kl": 0.013073576512397267, "grad_norm": 0.09993267804384232, "seconds": 501.1396330000134}
{"step": 57, "reward": -0.1177083333333333, "valid_rate": 0.625, "accuracy_change": 0.41166666666666674, "skipped_groups": 0, "loss": 0.000612383708357811, "kl": 0.015309834212530404, "grad_norm": 0.46539902687072754, "seconds": 2031.2142172000022}
{"step": 58, "reward": 0.32999999999999996, "valid_rate": 1.0, "accuracy_change": 0.32999999999999996, "skipped_groups": 0, "loss": 0.00039625540375709534, "kl": 0.009906698454869911, "grad_norm": 0.09938817471265793, "seconds": 670.9866217999952}
{"step": 59, "reward": 0.47291666666666665, "valid_rate": 1.0, "accuracy_change": 0.47291666666666665, "skipped_groups": 0, "loss": 0.00048219598829746246, "kl": 0.012054697523126379, "grad_norm": 0.30074262619018555, "seconds": 599.7383954999968}
{"step": 60, "reward": 0.6004166666666667, "valid_rate": 1.0, "accuracy_change": 0.6004166666666667, "skipped_groups": 0, "loss": 0.0006772186607122421, "kl": 0.0169303840957582, "grad_norm": 0.12907418608665466, "seconds": 636.224371600023}
```

`artifacts/runs/grpo_down_proj/logs/train.jsonl` (60 rows)

```json
{"step": 41, "reward": 0.026385016472389375, "valid_rate": 0.9375, "accuracy_change": 0.15955555555555553, "skipped_groups": 0, "loss": 0.0006103431805968285, "kl": 0.015257690567523241, "grad_norm": 0.45995014905929565, "seconds": 465.93871870000294}
{"step": 42, "reward": 0.5200463281284706, "valid_rate": 0.875, "accuracy_change": 0.46476190476190476, "skipped_groups": 0, "loss": 0.0005918126553297043, "kl": 0.014795384340686724, "grad_norm": 0.2682003378868103, "seconds": 790.8394494000022}
{"step": 43, "reward": 0.06472153766856845, "valid_rate": 0.875, "accuracy_change": 0.2619047619047619, "skipped_groups": 0, "loss": 0.0005312111752573401, "kl": 0.013280053142807446, "grad_norm": 0.2578405439853668, "seconds": 974.4291653999971}
{"step": 44, "reward": 0.4091620663286692, "valid_rate": 1.0, "accuracy_change": 0.37, "skipped_groups": 0, "loss": 0.0006872639060020447, "kl": 0.01718236444867216, "grad_norm": 0.1287018358707428, "seconds": 461.61921710000024}
{"step": 45, "reward": 0.1354549562752557, "valid_rate": 0.9375, "accuracy_change": 0.32, "skipped_groups": 0, "loss": 0.0005694106221199036, "kl": 0.014235260146961082, "grad_norm": 0.5993818640708923, "seconds": 411.36645500000304}
{"step": 46, "reward": 0.8100560592167313, "valid_rate": 1.0, "accuracy_change": 0.39843750000000006, "skipped_groups": 0, "loss": 0.0005235376302152872, "kl": 0.01308889759820886, "grad_norm": 0.10521341115236282, "seconds": 539.1886289000031}
{"step": 47, "reward": 0.4615382288215915, "valid_rate": 1.0, "accuracy_change": 0.511875, "skipped_groups": 0, "loss": 0.0005595854017883539, "kl": 0.01398937816702528, "grad_norm": 0.0455050989985466, "seconds": 522.4807013999962}
{"step": 48, "reward": 0.45853833013796247, "valid_rate": 1.0, "accuracy_change": 0.35750000000000004, "skipped_groups": 0, "loss": 0.0006071534007787704, "kl": 0.015178514804574661, "grad_norm": 0.13646599650382996, "seconds": 504.5532891000039}
{"step": 49, "reward": 0.25780304992416253, "valid_rate": 0.9375, "accuracy_change": 0.5644444444444445, "skipped_groups": 0, "loss": 0.0006837658584117889, "kl": 0.017094069786253385, "grad_norm": 0.49743661284446716, "seconds": 450.80003209999995}
{"step": 50, "reward": 0.5549652982079714, "valid_rate": 1.0, "accuracy_change": 0.5740625, "skipped_groups": 0, "loss": 0.0005528386682271957, "kl": 0.013820747990394011, "grad_norm": 0.045282427221536636, "seconds": 464.7547254000019}
{"step": 51, "reward": 0.4001465204705406, "valid_rate": 1.0, "accuracy_change": 0.5338541666666667, "skipped_groups": 0, "loss": 0.0005611665546894073, "kl": 0.014029952624696307, "grad_norm": 0.17625468969345093, "seconds": 535.4933687000012}
{"step": 52, "reward": 0.8080237782764015, "valid_rate": 1.0, "accuracy_change": 0.4427083333333333, "skipped_groups": 0, "loss": 0.0005466155707836151, "kl": 0.013665207174199168, "grad_norm": 0.11962448060512543, "seconds": 479.17276760000095}
{"step": 53, "reward": 0.0958988837858973, "valid_rate": 0.875, "accuracy_change": 0.2892857142857143, "skipped_groups": 0, "loss": 0.0006442628800868988, "kl": 0.016107058778288774, "grad_norm": 0.13610316812992096, "seconds": 555.6467743999965}
{"step": 54, "reward": 0.3332991525219404, "valid_rate": 0.9375, "accuracy_change": 0.515, "skipped_groups": 0, "loss": 0.0007041189819574356, "kl": 0.017602567852009088, "grad_norm": 0.5066906809806824, "seconds": 457.7621033000032}
{"step": 55, "reward": 0.593925099101034, "valid_rate": 1.0, "accuracy_change": 0.3848958333333334, "skipped_groups": 0, "loss": 0.000661035068333149, "kl": 0.016525897714018356, "grad_norm": 0.04916113242506981, "seconds": 425.63135400000465}
{"step": 56, "reward": 0.19462737104234595, "valid_rate": 1.0, "accuracy_change": 0.41875, "skipped_groups": 0, "loss": 0.0008043330162763596, "kl": 0.02010829768551048, "grad_norm": 0.23542265594005585, "seconds": 420.4604642999984}
{"step": 57, "reward": 0.48939096947384925, "valid_rate": 1.0, "accuracy_change": 0.41250000000000003, "skipped_groups": 0, "loss": 0.000660003162920475, "kl": 0.016500328136316966, "grad_norm": 0.20669250190258026, "seconds": 527.734197800004}
{"step": 58, "reward": 0.8017422257966246, "valid_rate": 1.0, "accuracy_change": 0.39, "skipped_groups": 0, "loss": 0.0005713440477848053, "kl": 0.01428362129809102, "grad_norm": 0.08918683975934982, "seconds": 491.1545253000004}
{"step": 59, "reward": 0.591946341730727, "valid_rate": 1.0, "accuracy_change": 0.46041666666666664, "skipped_groups": 0, "loss": 0.000503100105561316, "kl": 0.01257826569781173, "grad_norm": 0.10105109959840775, "seconds": 585.0768951000064}
{"step": 60, "reward": 0.9599229042098159, "valid_rate": 1.0, "accuracy_change": 0.6091666666666666, "skipped_groups": 1, "loss": 0.0005944669246673584, "kl": 0.014861445190035738, "grad_norm": 0.04083844646811485, "seconds": 498.7144772000029}
```

`artifacts/runs/grpo_down_proj_120/logs/train.jsonl` (120 rows)

```json
{"step": 101, "reward": 0.37826365385844835, "valid_rate": 0.9375, "accuracy_change": 0.31999999999999995, "skipped_groups": 0, "loss": 0.0014849104918539524, "kl": 0.03712275321595371, "grad_norm": 0.2287009060382843, "seconds": 495.6680735000118}
{"step": 102, "reward": 0.6119893238916121, "valid_rate": 0.9375, "accuracy_change": 0.38333333333333336, "skipped_groups": 0, "loss": 0.0011455875937826931, "kl": 0.028639471016504103, "grad_norm": 0.1662471741437912, "seconds": 795.7050925999938}
{"step": 103, "reward": 0.6453202036428654, "valid_rate": 1.0, "accuracy_change": 0.5177083333333334, "skipped_groups": 0, "loss": 0.0010157879441976547, "kl": 0.02539423251437256, "grad_norm": 0.12368173152208328, "seconds": 579.8642712000001}
{"step": 104, "reward": 0.7946111421845854, "valid_rate": 1.0, "accuracy_change": 0.62125, "skipped_groups": 0, "loss": 0.001248486340045929, "kl": 0.03121225954964757, "grad_norm": 0.13777579367160797, "seconds": 497.050276199996}
{"step": 105, "reward": 0.6456945235286549, "valid_rate": 0.9375, "accuracy_change": 0.4613333333333333, "skipped_groups": 0, "loss": 0.001021666917949915, "kl": 0.02554144838359207, "grad_norm": 0.21868138015270233, "seconds": 707.5548436999961}
{"step": 106, "reward": 0.34154796492657624, "valid_rate": 0.9375, "accuracy_change": 0.29555555555555557, "skipped_groups": 0, "loss": 0.0014524860307574272, "kl": 0.03631202048563864, "grad_norm": 0.12946376204490662, "seconds": 938.5175102999929}
{"step": 107, "reward": 1.05157782223395, "valid_rate": 1.0, "accuracy_change": 0.546875, "skipped_groups": 0, "loss": 0.0012629292905330658, "kl": 0.03157322283368558, "grad_norm": 0.16937924921512604, "seconds": 530.5889700000116}
{"step": 108, "reward": 0.2774950115988031, "valid_rate": 0.9375, "accuracy_change": 0.425, "skipped_groups": 0, "loss": 0.0011891070753335953, "kl": 0.029727413075306686, "grad_norm": 0.34241315722465515, "seconds": 536.666121599992}
{"step": 109, "reward": 0.827523401917036, "valid_rate": 1.0, "accuracy_change": 0.5348958333333333, "skipped_groups": 0, "loss": 0.001216443139128387, "kl": 0.030410690640565008, "grad_norm": 0.07509111613035202, "seconds": 520.3598977000074}
{"step": 110, "reward": 0.7851840266521322, "valid_rate": 0.9375, "accuracy_change": 0.4582222222222222, "skipped_groups": 1, "loss": 0.0010232767090201378, "kl": 0.025581090711057186, "grad_norm": 0.28052136301994324, "seconds": 460.7682031000004}
{"step": 111, "reward": 0.73340141325801, "valid_rate": 1.0, "accuracy_change": 0.370625, "skipped_groups": 0, "loss": 0.0014958456158638, "kl": 0.03739597476305789, "grad_norm": 0.3472520411014557, "seconds": 497.85837080000783}
{"step": 112, "reward": 0.7556635740836282, "valid_rate": 0.9375, "accuracy_change": 0.6106666666666667, "skipped_groups": 0, "loss": 0.0009444952011108398, "kl": 0.02361207193462178, "grad_norm": 0.17028158903121948, "seconds": 1062.1321367000055}
{"step": 113, "reward": 0.6887275014480111, "valid_rate": 1.0, "accuracy_change": 0.4275, "skipped_groups": 0, "loss": 0.0009045787155628204, "kl": 0.02261582752907998, "grad_norm": 0.06502891331911087, "seconds": 576.0476057999913}
{"step": 114, "reward": 0.36932727933162823, "valid_rate": 1.0, "accuracy_change": 0.41875000000000007, "skipped_groups": 1, "loss": 0.0009416714310646057, "kl": 0.023541945032775402, "grad_norm": 0.06283720582723618, "seconds": 443.38725919999706}
{"step": 115, "reward": 0.6952548044694897, "valid_rate": 1.0, "accuracy_change": 0.38541666666666663, "skipped_groups": 0, "loss": 0.0009332969784736633, "kl": 0.023332901182584465, "grad_norm": 0.1337897777557373, "seconds": 509.2139418000006}
{"step": 116, "reward": 0.822128603449916, "valid_rate": 1.0, "accuracy_change": 0.5189583333333333, "skipped_groups": 0, "loss": 0.0007228958420455456, "kl": 0.018072637209115783, "grad_norm": 0.09037233889102936, "seconds": 539.8384375999885}
{"step": 117, "reward": 0.5207591810655624, "valid_rate": 1.0, "accuracy_change": 0.4145833333333333, "skipped_groups": 0, "loss": 0.0009131468832492828, "kl": 0.022828856017440557, "grad_norm": 0.0848151445388794, "seconds": 535.699068899994}
{"step": 118, "reward": 0.4551006066426635, "valid_rate": 0.8125, "accuracy_change": 0.46923076923076923, "skipped_groups": 0, "loss": 0.0009614140726625919, "kl": 0.024035126727540046, "grad_norm": 0.3077460825443268, "seconds": 1151.6556229999987}
{"step": 119, "reward": 0.41123125255883985, "valid_rate": 1.0, "accuracy_change": 0.49895833333333334, "skipped_groups": 0, "loss": 0.000824272632598877, "kl": 0.020607379512512125, "grad_norm": 0.20464789867401123, "seconds": 961.241629799988}
{"step": 120, "reward": 0.640235882650207, "valid_rate": 1.0, "accuracy_change": 0.5177083333333333, "skipped_groups": 0, "loss": 0.0009253714233636856, "kl": 0.02313473413232714, "grad_norm": 0.09290262311697006, "seconds": 616.6791859000077}
```

`artifacts/runs/grpo_down_proj_seed43/logs/train.jsonl` (60 rows)

```json
{"step": 41, "reward": 0.15592432539910084, "valid_rate": 0.9375, "accuracy_change": 0.2262222222222222, "skipped_groups": 0, "loss": 0.00018512457609176636, "kl": 0.004628379541827599, "grad_norm": 0.2649767994880676, "seconds": 557.7217993000013}
{"step": 42, "reward": 0.4807821990378821, "valid_rate": 0.8125, "accuracy_change": 0.5092307692307693, "skipped_groups": 0, "loss": 0.000232035294175148, "kl": 0.005800815313705243, "grad_norm": 0.19470827281475067, "seconds": 1167.4234245999978}
{"step": 43, "reward": 0.09087466308691854, "valid_rate": 0.875, "accuracy_change": 0.21619047619047618, "skipped_groups": 0, "loss": 0.00024031195789575577, "kl": 0.006007365795085207, "grad_norm": 0.1557365208864212, "seconds": 863.5324183999983}
{"step": 44, "reward": 0.40921234540757734, "valid_rate": 0.9375, "accuracy_change": 0.3751111111111111, "skipped_groups": 0, "loss": 0.00021259021013975143, "kl": 0.0053139550909691025, "grad_norm": 0.15125598013401031, "seconds": 726.9866217999952}
{"step": 45, "reward": 0.3230065236993444, "valid_rate": 1.0, "accuracy_change": 0.38333333333333336, "skipped_groups": 0, "loss": 0.00024249334819614887, "kl": 0.00606187574157957, "grad_norm": 0.13125453889369965, "seconds": 466.9353579999952}
{"step": 46, "reward": 0.723185831597463, "valid_rate": 1.0, "accuracy_change": 0.3729166666666667, "skipped_groups": 0, "loss": 0.0002704942598938942, "kl": 0.006762065448128851, "grad_norm": 0.2226020246744156, "seconds": 558.2289554000017}
{"step": 47, "reward": 0.44249825243100843, "valid_rate": 1.0, "accuracy_change": 0.5283333333333333, "skipped_groups": 0, "loss": 0.00019432464614510536, "kl": 0.004858570209762547, "grad_norm": 0.07930084317922592, "seconds": 614.9258754000039}
{"step": 48, "reward": 0.41100110960018355, "valid_rate": 0.9375, "accuracy_change": 0.4376666666666667, "skipped_groups": 0, "loss": 0.0002691000699996948, "kl": 0.00672685906465631, "grad_norm": 0.1890297383069992, "seconds": 872.3074884000016}
{"step": 49, "reward": 0.3609431973270451, "valid_rate": 1.0, "accuracy_change": 0.5750000000000001, "skipped_groups": 0, "loss": 0.00012609176337718964, "kl": 0.003152132048853673, "grad_norm": 0.1167222186923027, "seconds": 467.1259461000009}
{"step": 50, "reward": 0.5594424456464911, "valid_rate": 1.0, "accuracy_change": 0.5903125, "skipped_groups": 0, "loss": 0.00019679777324199677, "kl": 0.004920150589896366, "grad_norm": 0.06348296254873276, "seconds": 521.9836064999981}
{"step": 51, "reward": 0.3749269654246745, "valid_rate": 1.0, "accuracy_change": 0.5286458333333334, "skipped_groups": 0, "loss": 0.0001725396141409874, "kl": 0.004313835655921139, "grad_norm": 0.09084700793027878, "seconds": 511.9195028999966}
{"step": 52, "reward": 0.7513671849980407, "valid_rate": 1.0, "accuracy_change": 0.4125, "skipped_groups": 0, "loss": 0.0003732649493031204, "kl": 0.009331805325928144, "grad_norm": 0.06034684553742409, "seconds": 554.261265000001}
{"step": 53, "reward": 0.29638586893755325, "valid_rate": 1.0, "accuracy_change": 0.3052083333333333, "skipped_groups": 0, "loss": 0.000494547450216487, "kl": 0.012363977206405252, "grad_norm": 0.07757296413183212, "seconds": 517.844866899999}
{"step": 54, "reward": 0.33608243543800204, "valid_rate": 1.0, "accuracy_change": 0.4771875, "skipped_groups": 0, "loss": 0.0006749844178557396, "kl": 0.016874446453584824, "grad_norm": 0.21188147366046906, "seconds": 490.7192553000059}
{"step": 55, "reward": 0.6053693690264481, "valid_rate": 1.0, "accuracy_change": 0.371875, "skipped_groups": 0, "loss": 0.0005388595163822174, "kl": 0.013471125537762418, "grad_norm": 0.11701089888811111, "seconds": 466.91352120000374}
{"step": 56, "reward": 0.28739907930915554, "valid_rate": 1.0, "accuracy_change": 0.475, "skipped_groups": 0, "loss": 0.00032873230520635843, "kl": 0.008218449896958191, "grad_norm": 0.06296110153198242, "seconds": 454.1734526999935}
{"step": 57, "reward": 0.4851754980811772, "valid_rate": 1.0, "accuracy_change": 0.40937500000000004, "skipped_groups": 0, "loss": 0.006626067392062396, "kl": 0.16565135097698658, "grad_norm": 4.174084663391113, "seconds": 618.9644713000016}
{"step": 58, "reward": 0.7888988158779102, "valid_rate": 1.0, "accuracy_change": 0.4025, "skipped_groups": 0, "loss": 0.0005382457748055458, "kl": 0.013456371569191106, "grad_norm": 0.0787741020321846, "seconds": 561.5744028000045}
{"step": 59, "reward": 0.46932513257112685, "valid_rate": 0.9375, "accuracy_change": 0.48666666666666664, "skipped_groups": 0, "loss": 0.0001431016717106104, "kl": 0.003577166295144707, "grad_norm": 0.10111179947853088, "seconds": 974.6170730999947}
{"step": 60, "reward": 0.696447724532918, "valid_rate": 0.9375, "accuracy_change": 0.5133333333333333, "skipped_groups": 0, "loss": 9.630061686038971e-05, "kl": 0.0024075261480902554, "grad_norm": 0.37923645973205566, "seconds": 1310.107667400007}
```

`artifacts/runs/grpo_down_proj_seed44/logs/train.jsonl` (60 rows)

```json
{"step": 41, "reward": 0.22924678031044704, "valid_rate": 1.0, "accuracy_change": 0.22291666666666665, "skipped_groups": 0, "loss": 0.0014944244176149368, "kl": 0.03736119228415191, "grad_norm": 0.09254282712936401, "seconds": 419.27131589999954}
{"step": 42, "reward": 0.6391419769575198, "valid_rate": 0.875, "accuracy_change": 0.5380952380952381, "skipped_groups": 0, "loss": 0.0010739387944340706, "kl": 0.026849019282963127, "grad_norm": 0.2558903396129608, "seconds": 858.1460295999996}
{"step": 43, "reward": 0.12457087429007518, "valid_rate": 0.9375, "accuracy_change": 0.24755555555555556, "skipped_groups": 0, "loss": 0.0012111316318623722, "kl": 0.03027852054219693, "grad_norm": 0.11196062713861465, "seconds": 670.3875044999995}
{"step": 44, "reward": 0.49205365679304436, "valid_rate": 1.0, "accuracy_change": 0.3975, "skipped_groups": 0, "loss": 0.001643626019358635, "kl": 0.04109029925893992, "grad_norm": 0.16985014081001282, "seconds": 427.09577439999885}
{"step": 45, "reward": 0.2775071381125599, "valid_rate": 1.0, "accuracy_change": 0.34375, "skipped_groups": 0, "loss": 0.0015977970324456692, "kl": 0.039944453979842365, "grad_norm": 0.13522100448608398, "seconds": 384.38938400000006}
{"step": 46, "reward": 0.8540570048217584, "valid_rate": 1.0, "accuracy_change": 0.4010416666666667, "skipped_groups": 0, "loss": 0.0015720264054834843, "kl": 0.03930054244119674, "grad_norm": 0.16437502205371857, "seconds": 449.7215247999993}
{"step": 47, "reward": 0.3749412996403408, "valid_rate": 1.0, "accuracy_change": 0.47354166666666664, "skipped_groups": 0, "loss": 0.001360509661026299, "kl": 0.03401210531592369, "grad_norm": 0.2575773596763611, "seconds": 527.4249012}
{"step": 48, "reward": 0.47707076780265195, "valid_rate": 1.0, "accuracy_change": 0.41250000000000003, "skipped_groups": 0, "loss": 0.0016473960131406784, "kl": 0.04118482582271099, "grad_norm": 0.12453335523605347, "seconds": 429.79136039999867}
{"step": 49, "reward": 0.20852800219630202, "valid_rate": 0.9375, "accuracy_change": 0.5577777777777778, "skipped_groups": 0, "loss": 0.001937367022037506, "kl": 0.048434201860800385, "grad_norm": 0.3071683645248413, "seconds": 522.2160007000002}
{"step": 50, "reward": 0.44693474506035263, "valid_rate": 0.9375, "accuracy_change": 0.5630000000000001, "skipped_groups": 0, "loss": 0.001520603895187378, "kl": 0.03801533323712647, "grad_norm": 0.33965209126472473, "seconds": 493.0596416999997}
{"step": 51, "reward": 0.16815182162487566, "valid_rate": 0.875, "accuracy_change": 0.5428571428571429, "skipped_groups": 0, "loss": 0.0014022411778569221, "kl": 0.03505589027190581, "grad_norm": 0.19031980633735657, "seconds": 1318.141026700001}
{"step": 52, "reward": 0.689064635898103, "valid_rate": 0.9375, "accuracy_change": 0.4255555555555556, "skipped_groups": 0, "loss": 0.0012870747596025467, "kl": 0.03217658307403326, "grad_norm": 0.18314525485038757, "seconds": 544.2216671000006}
{"step": 53, "reward": 0.07718696493733058, "valid_rate": 0.875, "accuracy_change": 0.3273809523809524, "skipped_groups": 0, "loss": 0.001728355884552002, "kl": 0.04320893145631999, "grad_norm": 0.15951400995254517, "seconds": 926.5663089999998}
{"step": 54, "reward": 0.44839479542220945, "valid_rate": 1.0, "accuracy_change": 0.5209374999999999, "skipped_groups": 0, "loss": 0.001473751850426197, "kl": 0.036844328162260354, "grad_norm": 0.09196945279836655, "seconds": 440.2241662999986}
{"step": 55, "reward": 0.5136760458539356, "valid_rate": 0.9375, "accuracy_change": 0.3811111111111111, "skipped_groups": 0, "loss": 0.0016430532559752464, "kl": 0.041076300432905555, "grad_norm": 0.16270829737186432, "seconds": 774.7794273}
{"step": 56, "reward": 0.20617455135410032, "valid_rate": 0.9375, "accuracy_change": 0.46444444444444444, "skipped_groups": 0, "loss": 0.001733550801873207, "kl": 0.04333868122193962, "grad_norm": 0.2130756974220276, "seconds": 390.47445549999975}
{"step": 57, "reward": 0.4037744476125227, "valid_rate": 0.9375, "accuracy_change": 0.4188888888888889, "skipped_groups": 0, "loss": 0.0016228081658482552, "kl": 0.040569720207713544, "grad_norm": 0.3003779649734497, "seconds": 608.787610899999}
{"step": 58, "reward": 0.8879424186571852, "valid_rate": 1.0, "accuracy_change": 0.41750000000000004, "skipped_groups": 0, "loss": 0.0015827948227524757, "kl": 0.03956944670062512, "grad_norm": 0.16171661019325256, "seconds": 464.4237326000002}
{"step": 59, "reward": 0.5351730485006556, "valid_rate": 1.0, "accuracy_change": 0.48124999999999996, "skipped_groups": 0, "loss": 0.0011719288304448128, "kl": 0.029298068780917674, "grad_norm": 0.12744870781898499, "seconds": 641.2699038999999}
{"step": 60, "reward": 0.9467786309037667, "valid_rate": 1.0, "accuracy_change": 0.548125, "skipped_groups": 1, "loss": 0.0012715011835098267, "kl": 0.03178760735318065, "grad_norm": 0.04411773383617401, "seconds": 440.083047600001}
```

### 10.4 Last 20 lines of each runner log

`artifacts/runs/checks.log`

```text
﻿2026-12-25 02:19:09  start gemma seed 43 against ICL and LoRA (attempt 1 of 2)
2026-12-25 02:19:09  done gemma seed 43 against ICL and LoRA
2026-12-25 02:19:09  start gemma seed 44 against ICL and LoRA (attempt 1 of 2)
2026-12-25 02:19:10  done gemma seed 44 against ICL and LoRA
2026-12-25 02:19:10  start behaviour of the down_proj editors (attempt 1 of 2)
2026-12-25 02:19:11  done behaviour of the down_proj editors
2026-12-25 02:19:11  all check runs finished
```

`artifacts/runs/gemma.log`

```text
2026-12-10 13:42:06  done warm-up editor
2026-12-10 13:42:06  start GRPO editor (attempt 1 of 3)
2026-12-10 14:45:44  done GRPO editor
2026-12-10 14:45:44  start LoRA search (attempt 1 of 3)
2026-12-10 16:11:41  done LoRA search
2026-12-10 16:11:41  start LoRA evaluation (attempt 1 of 3)
2026-12-10 16:15:32  failed LoRA evaluation with exit code -1073741510
2026-12-10 18:25:13  start kernel smoke test (attempt 1 of 3)
2026-12-10 18:26:32  done kernel smoke test
2026-12-10 18:26:32  start warm-up editor (attempt 1 of 3)
2026-12-10 18:27:01  done warm-up editor
2026-12-10 18:27:01  start GRPO editor (attempt 1 of 3)
2026-12-10 18:27:06  done GRPO editor
2026-12-10 18:27:06  start LoRA search (attempt 1 of 3)
2026-12-10 18:27:16  done LoRA search
2026-12-10 18:27:16  start LoRA evaluation (attempt 1 of 3)
2026-12-10 18:44:34  done LoRA evaluation
2026-12-10 18:44:38  start comparison (attempt 1 of 3)
2026-12-10 18:44:44  done comparison
2026-12-10 18:44:48  all Gemma runs finished
```

`artifacts/runs/generalization.log`

```text
2026-12-12 12:24:58  start ag_news warm-up editor (attempt 2 of 5)
2026-12-12 14:10:22  done ag_news warm-up editor
2026-12-12 14:10:22  start ag_news GRPO editor (attempt 1 of 5)
2026-12-14 01:43:11  start trec warm-up editor (attempt 1 of 5)
2026-12-14 01:43:58  done trec warm-up editor
2026-12-14 01:43:58  start trec GRPO editor (attempt 1 of 5)
2026-12-14 01:44:03  done trec GRPO editor
2026-12-14 01:44:03  start trec LoRA evaluation (attempt 1 of 5)
2026-12-14 01:44:20  done trec LoRA evaluation
2026-12-14 01:44:20  start trec comparison (attempt 1 of 5)
2026-12-14 01:44:20  done trec comparison
2026-12-14 01:44:20  start ag_news warm-up editor (attempt 1 of 5)
2026-12-14 01:44:26  done ag_news warm-up editor
2026-12-14 01:44:26  start ag_news GRPO editor (attempt 1 of 5)
2026-12-14 03:03:33  done ag_news GRPO editor
2026-12-14 03:03:33  start ag_news LoRA evaluation (attempt 1 of 5)
2026-12-14 03:26:38  done ag_news LoRA evaluation
2026-12-14 03:26:38  start ag_news comparison (attempt 1 of 5)
2026-12-14 03:26:39  done ag_news comparison
2026-12-14 03:26:39  all generalization runs finished
```

`artifacts/runs/phase_a.log`

```text
2026-12-14 14:29:50  start trec phase A comparison without untrained (attempt 1 of 5)
2026-12-14 14:29:50  done trec phase A comparison without untrained
2026-12-14 14:29:50  start ag_news phase A comparison without untrained (attempt 1 of 5)
2026-12-14 14:29:50  done ag_news phase A comparison without untrained
2026-12-14 14:29:50  start gemma phase A comparison without untrained (attempt 1 of 5)
2026-12-14 14:29:50  done gemma phase A comparison without untrained
2026-12-14 14:29:50  start clinc untrained editor (attempt 1 of 5)
2026-12-15 02:18:24  start clinc untrained editor (attempt 1 of 5)
2026-12-15 05:41:22  done clinc untrained editor
2026-12-15 05:41:22  start trec untrained editor (attempt 1 of 5)
2026-12-15 09:39:13  done trec untrained editor
2026-12-15 09:39:13  start ag_news untrained editor (attempt 1 of 5)
2026-12-15 15:12:46  done ag_news untrained editor
2026-12-15 15:12:46  start clinc phase A comparison with untrained (attempt 1 of 5)
2026-12-15 15:12:46  done clinc phase A comparison with untrained
2026-12-15 15:12:46  start trec phase A comparison with untrained (attempt 1 of 5)
2026-12-15 15:12:47  done trec phase A comparison with untrained
2026-12-15 15:12:47  start ag_news phase A comparison with untrained (attempt 1 of 5)
2026-12-15 15:12:47  done ag_news phase A comparison with untrained
2026-12-15 15:12:47  all phase A runs finished
```

`artifacts/runs/phase_b.log`

```text
2026-12-19 10:12:58  done ag_news 24-layer LoRA
2026-12-19 10:12:58  start ag_news layer-18 LoRA (attempt 1 of 5)
2026-12-19 10:27:35  done ag_news layer-18 LoRA
2026-12-19 10:27:35  start ag_news GRPO editor (attempt 1 of 5)
2026-12-19 12:50:12  done ag_news GRPO editor
2026-12-19 12:50:12  start ag_news warm-up editor (attempt 1 of 5)
2026-12-19 15:07:31  failed ag_news warm-up editor with exit code 1
2026-12-19 15:07:31  start ag_news warm-up editor (attempt 2 of 5)
2026-12-19 17:02:29  done ag_news warm-up editor
2026-12-19 17:02:29  start ag_news selections (attempt 1 of 5)
2026-12-19 17:02:30  done ag_news selections
2026-12-19 17:02:30  start ag_news selections, 4 layers (attempt 1 of 5)
2026-12-19 17:02:30  done ag_news selections, 4 layers
2026-12-19 17:02:30  start ag_news selections, GRPO editor (attempt 1 of 5)
2026-12-19 17:02:30  done ag_news selections, GRPO editor
2026-12-19 17:02:30  start ag_news selections, warm-up editor (attempt 1 of 5)
2026-12-19 17:02:30  done ag_news selections, warm-up editor
2026-12-19 17:02:30  start ag_news phase B comparison (attempt 1 of 5)
2026-12-19 17:02:31  done ag_news phase B comparison
2026-12-19 17:02:31  all phase B runs finished
```

`artifacts/runs/phase_c_pc.log`

```text
2026-12-20 11:12:51  done GRPO
2026-12-20 11:12:51  start gemma GRPO editor (attempt 1 of 5)
2026-12-20 13:39:24  done gemma GRPO editor
2026-12-20 13:39:24  start qwen GRPO editor (attempt 1 of 5)
2026-12-20 15:57:59  done qwen GRPO editor
2026-12-20 15:57:59  start gemma warm-up editor (attempt 1 of 5)
2026-12-20 17:25:06  failed gemma warm-up editor with exit code 1
2026-12-20 17:25:06  start gemma warm-up editor (attempt 2 of 5)
2026-12-20 18:37:09  done gemma warm-up editor
2026-12-20 18:37:09  start qwen warm-up editor (attempt 1 of 5)
2026-12-20 20:49:05  done qwen warm-up editor
2026-12-20 20:49:05  start selections, gemma (attempt 1 of 5)
2026-12-20 20:49:05  done selections, gemma
2026-12-20 20:49:05  start selections, qwen (attempt 1 of 5)
2026-12-20 20:49:05  done selections, qwen
2026-12-20 20:49:05  start qwen comparison (attempt 1 of 5)
2026-12-20 20:49:06  done qwen comparison
2026-12-20 20:49:06  start gemma comparison (attempt 1 of 5)
2026-12-20 20:49:06  done gemma comparison
2026-12-20 20:49:06  all phase C runs finished
```

`artifacts/runs/phase_d.log`

```text
﻿2026-12-21 02:10:00  start locality grpo_down_proj (attempt 1 of 5)
2026-12-21 02:38:37  done locality grpo_down_proj
2026-12-21 02:38:37  start locality grpo (attempt 1 of 5)
2026-12-21 03:07:34  done locality grpo
2026-12-21 03:07:34  start locality scripted_select (attempt 1 of 5)
2026-12-21 03:36:07  done locality scripted_select
2026-12-21 03:36:07  start locality lora_24 (attempt 1 of 5)
2026-12-21 04:36:39  done locality lora_24
2026-12-21 04:36:39  start locality lora_layer18 (attempt 1 of 5)
2026-12-21 05:12:05  done locality lora_layer18
2026-12-21 05:12:05  start locality comparison (attempt 1 of 5)
2026-12-21 05:12:27  done locality comparison
2026-12-21 05:12:27  all phase D runs finished
```

`artifacts/runs/phase_e.log`

```text
2026-12-23 16:43:22  start seed 43 gemma warm-up editor (attempt 1 of 5)
2026-12-23 19:02:19  done seed 43 gemma warm-up editor
2026-12-23 19:02:19  start seed 43 gemma selections, GRPO (attempt 1 of 5)
2026-12-23 19:02:19  done seed 43 gemma selections, GRPO
2026-12-23 19:02:19  start seed 43 gemma selections, warm-up (attempt 1 of 5)
2026-12-23 19:02:19  done seed 43 gemma selections, warm-up
2026-12-23 19:02:19  start seed 43 gemma comparison (attempt 1 of 5)
2026-12-23 19:02:20  done seed 43 gemma comparison
2026-12-23 19:02:20  start seed 44 gemma GRPO editor (attempt 1 of 5)
2026-12-23 21:25:15  done seed 44 gemma GRPO editor
2026-12-23 21:25:15  start seed 44 gemma warm-up editor (attempt 1 of 5)
2026-12-24 02:14:04  start seed 44 gemma warm-up editor (attempt 1 of 5)
2026-12-24 03:32:41  done seed 44 gemma warm-up editor
2026-12-24 03:32:41  start seed 44 gemma selections, GRPO (attempt 1 of 5)
2026-12-24 03:32:41  done seed 44 gemma selections, GRPO
2026-12-24 03:32:41  start seed 44 gemma selections, warm-up (attempt 1 of 5)
2026-12-24 03:32:41  done seed 44 gemma selections, warm-up
2026-12-24 03:32:41  start seed 44 gemma comparison (attempt 1 of 5)
2026-12-24 03:32:41  done seed 44 gemma comparison
2026-12-24 03:32:41  all phase E runs finished
```

`artifacts/runs/phase_e2.log`

```text
﻿2026-12-24 02:23:31  waiting for phase E to finish
2026-12-24 03:33:36  phase E is not running, starting phase E2
2026-12-24 03:33:36  start GRPO to 120 steps (attempt 1 of 5)
2026-12-24 04:07:59  failed GRPO to 120 steps with exit code 1
2026-12-24 04:07:59  start GRPO to 120 steps (attempt 2 of 5)
2026-12-24 12:09:28  failed GRPO to 120 steps with exit code 1
2026-12-24 12:09:28  start GRPO to 120 steps (attempt 3 of 5)
2026-12-24 12:57:17  failed GRPO to 120 steps with exit code 1
2026-12-24 12:57:17  start GRPO to 120 steps (attempt 4 of 5)
2026-12-24 13:31:22  failed GRPO to 120 steps with exit code 1
2026-12-24 13:31:22  start GRPO to 120 steps (attempt 5 of 5)
2026-12-24 14:27:32  done GRPO to 120 steps
2026-12-24 14:27:32  start qwen GRPO editor, 120 steps (attempt 1 of 5)
2026-12-24 16:50:48  done qwen GRPO editor, 120 steps
2026-12-24 16:50:48  start qwen selections, 120 steps (attempt 1 of 5)
2026-12-24 16:50:48  done qwen selections, 120 steps
2026-12-24 16:50:48  start qwen comparison, 120 steps (attempt 1 of 5)
2026-12-24 16:50:49  done qwen comparison, 120 steps
2026-12-24 16:50:49  all phase E2 runs finished
```

`artifacts/runs/phase_f.log`

```text
2026-12-25 09:38:45  start trec selections, warm-up editor (attempt 1 of 5)
2026-12-25 09:38:45  done trec selections, warm-up editor
2026-12-25 09:38:45  start trec comparison (attempt 1 of 5)
2026-12-25 09:38:46  done trec comparison
2026-12-25 09:38:46  start ag_news GRPO editor (attempt 1 of 5)
2026-12-25 14:39:26  failed ag_news GRPO editor with exit code 1
2026-12-25 14:39:26  start ag_news GRPO editor (attempt 2 of 5)
2026-12-25 14:48:17  failed ag_news GRPO editor with exit code 1
2026-12-25 14:48:17  start ag_news GRPO editor (attempt 3 of 5)
2026-12-25 15:21:33  done ag_news GRPO editor
2026-12-25 15:21:33  start ag_news warm-up editor (attempt 1 of 5)
2026-12-26 01:35:47  start ag_news warm-up editor (attempt 1 of 5)
2026-12-26 02:08:22  done ag_news warm-up editor
2026-12-26 02:08:22  start ag_news selections, GRPO editor (attempt 1 of 5)
2026-12-26 02:08:22  done ag_news selections, GRPO editor
2026-12-26 02:08:22  start ag_news selections, warm-up editor (attempt 1 of 5)
2026-12-26 02:08:22  done ag_news selections, warm-up editor
2026-12-26 02:08:22  start ag_news comparison (attempt 1 of 5)
2026-12-26 02:08:24  done ag_news comparison
2026-12-26 02:08:24  all phase F runs finished
```

`artifacts/runs/phase_g.log`

```text
2026-12-26 03:49:41  done selection, factor 0.5
2026-12-26 03:49:41  start locality, factor 0.5 (attempt 1 of 5)
2026-12-26 04:15:54  done locality, factor 0.5
2026-12-26 04:15:54  start recipe, factor 2.0 (attempt 1 of 5)
2026-12-26 04:33:36  done recipe, factor 2.0
2026-12-26 04:33:36  start selection, factor 2.0 (attempt 1 of 5)
2026-12-26 04:33:36  done selection, factor 2.0
2026-12-26 04:33:36  start locality, factor 2.0 (attempt 1 of 5)
2026-12-26 04:59:32  done locality, factor 2.0
2026-12-26 04:59:32  start recipe, factor 4.0 (attempt 1 of 5)
2026-12-26 05:20:40  done recipe, factor 4.0
2026-12-26 05:20:40  start selection, factor 4.0 (attempt 1 of 5)
2026-12-26 05:20:40  done selection, factor 4.0
2026-12-26 05:20:40  start locality, factor 4.0 (attempt 1 of 5)
2026-12-26 05:50:54  done locality, factor 4.0
2026-12-26 05:50:54  start accuracy comparison (attempt 1 of 5)
2026-12-26 05:50:55  done accuracy comparison
2026-12-26 05:50:55  start locality comparison (attempt 1 of 5)
2026-12-26 05:50:58  done locality comparison
2026-12-26 05:50:58  all phase G runs finished
```

`artifacts/runs/phase_h.log`

```text
﻿2026-12-26 23:21:20  start locality, GRPO editor at half size (attempt 1 of 5)
2026-12-27 01:14:55  done locality, GRPO editor at half size
2026-12-27 01:14:55  start locality comparison (attempt 1 of 5)
2026-12-27 01:14:59  done locality comparison
2026-12-27 01:14:59  all phase H runs finished
```

`artifacts/runs/phase_h2.log`

```text
﻿2026-12-27 13:37:53  waiting for phase I to finish
2026-12-27 14:17:53  start locality, GRPO editor shrunk by 0.75 (attempt 1 of 5)
2026-12-27 14:52:34  done locality, GRPO editor shrunk by 0.75
2026-12-27 14:52:34  start locality, GRPO editor shrunk by 0.25 (attempt 1 of 5)
2026-12-27 15:27:38  done locality, GRPO editor shrunk by 0.25
2026-12-27 15:27:38  start comparison against the full edit (attempt 1 of 5)
2026-12-27 15:27:41  done comparison against the full edit
2026-12-27 15:27:41  start comparison against LoRA (attempt 1 of 5)
2026-12-27 15:27:45  done comparison against LoRA
2026-12-27 15:27:45  all phase H2 runs finished
```

`artifacts/runs/phase_h2_gemma.log`

```text
﻿2026-12-27 18:50:07  start gemma locality, GRPO editor shrunk by 0.75 (attempt 1 of 5)
2026-12-27 19:38:44  done gemma locality, GRPO editor shrunk by 0.75
2026-12-27 19:38:44  start gemma locality, GRPO editor shrunk by 0.25 (attempt 1 of 5)
2026-12-27 20:25:04  done gemma locality, GRPO editor shrunk by 0.25
2026-12-27 20:25:04  start gemma comparison against the full edit (attempt 1 of 5)
2026-12-27 20:25:08  done gemma comparison against the full edit
2026-12-27 20:25:08  start gemma comparison against LoRA (attempt 1 of 5)
2026-12-27 20:25:11  done gemma comparison against LoRA
2026-12-27 20:25:11  all phase H2 gemma runs finished
```

`artifacts/runs/phase_i.log`

```text
﻿2026-12-27 01:24:58  start GRPO with accuracy reward (attempt 1 of 5)
2026-12-27 03:00:13  failed GRPO with accuracy reward with exit code 1
2026-12-27 03:00:13  start GRPO with accuracy reward (attempt 2 of 5)
2026-12-27 05:38:52  failed GRPO with accuracy reward with exit code 1
2026-12-27 05:38:52  start GRPO with accuracy reward (attempt 3 of 5)
2026-12-27 08:58:15  failed GRPO with accuracy reward with exit code 1
2026-12-27 08:58:15  start GRPO with accuracy reward (attempt 4 of 5)
2026-12-27 11:30:15  done GRPO with accuracy reward
2026-12-27 11:30:15  start qwen GRPO editor, accuracy reward (attempt 1 of 5)
2026-12-27 13:31:12  failed qwen GRPO editor, accuracy reward with exit code 1
2026-12-27 13:31:12  start qwen GRPO editor, accuracy reward (attempt 2 of 5)
2026-12-27 14:15:38  done qwen GRPO editor, accuracy reward
2026-12-27 14:15:38  start qwen selections, accuracy reward (attempt 1 of 5)
2026-12-27 14:15:39  done qwen selections, accuracy reward
2026-12-27 14:15:39  start qwen comparison, accuracy reward (attempt 1 of 5)
2026-12-27 14:15:40  done qwen comparison, accuracy reward
2026-12-27 14:15:40  all phase I runs finished
```

