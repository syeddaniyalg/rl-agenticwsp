# Deviations from the project proposal

This file compares the original proposal (`Group19_ProjectProposal.pdf`) with what the repository implements and reports, as of 2026-12-27. Each point gives the proposal's plan, what was done, and where the evidence is.

## 1. Major deviation: supervised warm-up before reinforcement learning

**Proposal (Sections 4.6, 5.4).** The editor is trained with GRPO alone, starting from the base Qwen3.5-9B. The KL reference policy is "the initial editor". The main comparison is the trained editor against the same editor before training.

**What was done.**
- A scripted recipe (`demos/policy.py`) produced 1,600 demonstration episodes.
- The editor was first fine-tuned on them (`training/sft.py`).
- GRPO then started from this warm-up adapter, and the KL reference is the warm-up adapter, not the base editor (`configs/grpo*.yaml`, `reference_adapter`).

**Reason.**
- The untrained editor produced a valid edit in only 2.5% of sessions (`results/analysis/phase_a_clinc.json`).
- With almost all sessions failing, the rewards inside a group would be identical. The GRPO advantage would then be zero and give no learning signal.

**Effect on the research question.**
- Against the untrained editor, the trained editor is far better (ΔAcc about +0.43 against about 0).
- Most of this gain comes from imitation. GRPO adds only about +0.02 to +0.04 over the warm-up editor (`results/analysis/phase_e_qwen_seed{42,43,44}.json`).
- About 95% of valid sessions follow the recipe template line by line (`results/analysis/episode_behaviour_down_proj.json`).
- Sub-question 1 (learnability through RL) is therefore answered for "imitation followed by RL", not for RL alone.

## 2. Design choices that the proposal left open

| Topic | Proposal | Implementation | Evidence |
|---|---|---|---|
| Edit form | A dense `delta_W` added to any layer. Low-rank updates of selected layers were named as a possible restriction. | Rank ≤ 8 updates u·vᵀ on MLP `down_proj` matrices only | `kernel/`, `apply_edit` |
| Kernel functions | `inspect_model`, `read_weights`, `run_target`, `evaluate_support`, `apply_edit`, `reset_target` | The same six, plus `get_activations`, `token_ids` and `final_edit` | `kernel/` |
| Sandbox | A sandboxed runtime | Locked down on 2026-12-09: no system commands, no file or network access, no hidden attributes | `results/history.md`, entry "Kernel Lockdown" |
| Reward | R = L_CE(θ) − L_CE(θ*) on held-out data, with a fixed penalty R_fail | The same, clipped to ±1.15, with R_fail = −1.15 | `training/grpo.py`, `kernel/server.py` |
| Advantage | Group-normalized, population standard deviation | The same. Groups with zero standard deviation are skipped. | `training/grpo.py` |
| GRPO loss | Eq. 18: mean over tokens per trajectory, then over trajectories and tasks | A single mean over all editor tokens in the batch | `training/grpo.py`, `trajectory_loss` |
| Policy updates | Ratio against π_old with clipping | One update per batch, so the ratio is always 1 and the clip never acts | `training/grpo.py` |
| Few-shot and held-out sizes | N = 10 few-shot and M = 50 held-out examples per task | 2 few-shot and 10 held-out examples per class (equal to the proposal for K = 5) | `configs/tasks.yaml` |
| Meta-test split | Intents used for meta-test are never used in training | Split by whole domain: 6 meta-train, 2 meta-test and 2 test domains (a stricter split) | `configs/tasks.yaml`, `data/` |
| Thinking mode | To be decided | Disabled | `configs/models.yaml`, `agent/prompt.py` |
| Hardware | PyTorch with CUDA | CUDA on the main machine; some target-only runs on Apple MPS | `results/history.md` |

## 3. Additions not in the proposal

**Baselines.** The proposal planned no edit, the untrained editor and an optional few-shot LoRA. The following were added:
- in-context learning (`scripts/icl_baseline.py`);
- the scripted recipe itself (`scripts/make_demos.py`);
- LoRA on layer 18 only, alongside LoRA on all layers (`training/reference_lora.py`).

**Support-loss selection.** Out of the 4 sessions per task, the session with the lowest few-shot loss is kept. This uses no held-out data (`scripts/select_by_support.py`).

**Statistics.** Paired bootstrap tests with Holm correction (`scripts/compare_methods.py`).

**Locality (side-effect) evaluation.** The loss change on general text, and the accuracy and loss change on unrelated tasks (`scripts/locality.py`, Phases D, G, H and H2).

**Edit-size studies.**
- A sweep over the recipe's edit size (Phase G).
- Shrinking the editor's edits to 0.75, 0.5 and 0.25 of their size (Phases H and H2).

**Ablations.**
- A corrected edit-size rule (Phase C).
- Seeds 43 and 44 (Phase E).
- 120 GRPO steps instead of 60 (Phase E2).
- An accuracy-based reward instead of the loss reward (Phase I).

## 4. Planned items that were not done

| Proposal item | Status |
|---|---|
| Scale the target to Qwen3.5-2B or Qwen3.5-4B "if time permits" (Section 5.1) | Not done |
| Measure base accuracy and keep only task configurations far from ceiling (Section 5.2) | No such filter was found in `data/` or `configs/tasks.yaml`. With random codes the base model is expected to be near chance, but this was not verified as a filter. |
| Compare with the untrained editor on the evaluation tasks (Section 5.5) | Done on 20 tasks only (Phase A), not on the 50-task test sets used for the main results |
| Report the fraction of parameters changed (Section 5.6) | Not reported. The relative edit norm and the number of edited matrices are reported instead. |
| Report held-out cross-entropy as a main metric (Section 5.6) | Recorded per session, but the main tables report accuracy change. The loss appears in the locality tables. |

## 5. Status of the three sub-questions

1. **Learnability.**
   - Against the untrained editor, the answer is yes: ΔAcc +0.43 to +0.49 against about 0.
   - Against the warm-up editor, RL adds only a small amount. It is significant in 2 of 3 Qwen seeds, and the means are similar after support selection.
2. **Task generalization.**
   - On unseen CLINC150 tasks, yes.
   - On TREC the gain is moderate (ΔAcc +0.17 to +0.25), and on AG News it is small (+0.08 to +0.14) (`results/analysis/phase_f_*.json`).
3. **Weight-space awareness.**
   - Partial transfer to Gemma 3 1B: ΔAcc +0.33 raw and +0.40 with selection. In-context learning and LoRA reach +0.51 to +0.53 (`results/analysis/phase_c_gemma_baselines.json`).
   - Transfer only worked after the edit-size rule was corrected (`results/analysis/phase_c_gemma_scale.json`).

## 6. The updated architecture figure (`architecture.tex`)

`architecture.tex` sits in the parent folder, outside this repository. It is a newer version of the proposal's Figure 1.

### 6.1 Changes from the proposal's figure

The new figure already shows these changes:

| Element | Proposal Figure 1 | `architecture.tex` | Matches the code |
|---|---|---|---|
| Reference policy | The initial editor | π_ref ← SFT(demos), the warm-up policy | Yes (`reference_adapter` in `configs/grpo*.yaml`) |
| Weight update | A general ΔW | Low-rank ΔW = UVᵀ | Yes (rank ≤ 8) |
| Reward | Held-out ΔL_CE only | ΔL_CE or ΔAcc, with R_fail if invalid | Yes (`reward: loss` or `accuracy`) |
| Locality | Not shown | Scaled edits θ_α = θ + αΔW, α ∈ (0, 1], scored on general text and unrelated tasks | Yes (`scripts/locality.py --shrink`, α ∈ {0.25, 0.5, 0.75, 1}) |
| Training scope | Not marked | GRPO marked as training only | Yes |

### 6.2 Where the figure does not match the code

1. **Initial editor policy.**
   - The figure shows the warm-up policy only as π_ref.
   - In the code, the trainable editor φ also starts from the warm-up adapter (`scripts/train_grpo.py`, line 132).
   - The figure should show φ₀ ← SFT(demos) as well.
2. **What the editor sees.**
   - The figure gives the editor D_fs = {(X_j, Y*_j)}.
   - The prompt also contains the base model's answer for each few-shot example ("model says: …", `agent/prompt.py`, `example_lines`). The editor therefore sees the triples (X, Y*, Y), as in the proposal.
3. **Optimizer.**
   - The figure writes the update as plain gradient descent, φ ← φ − η∇L.
   - The code uses AdamW with lr 1e-5 and gradient clipping at 1.0 (`scripts/train_grpo.py`, line 135).
4. **Range of α.**
   - The figure limits α to (0, 1].
   - This holds for the editor's edits. The recipe sweep (Phase G) also used factors 2 and 4, and those cannot be drawn with this range.
5. **Details that are not shown.** These are simplifications, not errors:
   - the reward clip (±1.15 or ±1.0);
   - edits restricted to `down_proj` with rank ≤ 8;
   - H_max = 12 and S = 8;
   - support-loss selection of the best of 4 sessions at evaluation;
   - the KL estimator used in the code (k3: exp(ref − cur) − (ref − cur) − 1).
6. **Notation.**
   - The figure indexes few-shot examples with j and trajectories with i.
   - The proposal uses i for few-shot examples and j for held-out examples.
   - The report should use one convention throughout.
