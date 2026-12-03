# Notation

Every symbol used in the proposal, with its meaning and where it is defined. "Eq." refers to the proposal's equation numbers.

## Tasks and Data

| Symbol | Meaning | Defined in |
|---|---|---|
| $\mathcal{T}$ | A task | 4.1 |
| $p(\mathcal{T})$ | Distribution of related tasks | 4.7 |
| $D = D_{fs} \cup D_{ho}$ | Task data | Eq. 1 |
| $D_{fs}$ | Few-shot examples $(X_i, Y^*_i)_{i=1}^{N}$, seen by the editor | Eq. 1 |
| $D_{ho}$ | Held-out examples $(X_j, Y^*_j)_{j=1}^{M}$, used only for the reward | Eq. 1 |
| $N$, $M$ | Sizes of $D_{fs}$ and $D_{ho}$ (initially 10 and 50) | Eq. 1, 5.2 |
| $X$ | Prompt | 4.1 |
| $Y^*$ | Preferred response (the true code) | 4.1 |
| $Y = f_\theta(X)$ | Response of the base model | 4.1 |
| $Y' = f_{\theta_*}(X)$ | Response of the edited model | 4.1 |
| $K$ (in 5.2) | Number of classes per task | 5.2 |

## Models

| Symbol | Meaning | Defined in |
|---|---|---|
| $\theta$ | Base model (fixed, reset each episode) | 4.1 |
| $f_\theta$ | Map from prompts to responses | 4.1 |
| $\Delta W$ | Weight update produced in an episode | 4.1 |
| $\theta_* = \theta + \Delta W$ | Edited model | 4.1, Eq. 4 |
| $\Delta W^*$ | Implicit optimum, never used as a target | Eq. 2 |
| $\phi$ | Editor (and its trainable parameters) | 4.1 |
| $\pi_\phi$ | Editor policy | 4.1 |
| $\pi_{\phi_{old}}$ | Policy that sampled the trajectories | Eq. 12 |
| $\pi_{ref}$ | Reference policy (the initial editor) | Eq. 17 |

## Kernel and Trajectories

| Symbol | Meaning | Defined in |
|---|---|---|
| $K$ (in 4.2) | Python kernel | 4.2 |
| $\mathcal{K}$ | Set of kernel functions | Eq. 3 |
| $\mathcal{A}$, $a$ | Action space (programs) and an action | 4.2 |
| $a_k$, $o_k$ | Action and observation at step $k$ | 4.2 |
| $h_k$ | History before step $k$ | 4.2 |
| $\tau$ | Trajectory $(a_1, o_1, \dots, a_H, o_H)$ | 4.2 |
| $H$ | Length of a trajectory | 4.2 |
| $H_{max}$ | Step budget | 4.2 |
| `FINAL_EDIT` | Completion signal | 4.2 |

## Objective

| Symbol | Meaning | Defined in |
|---|---|---|
| $\mathcal{L}_{CE}(\theta; D_{ho})$ | Held-out token-averaged cross-entropy on $Y^*$ | Eq. 7 |
| $R(\tau)$ | Reward: base loss minus edited loss | Eq. 8 |
| $R_{fail}$ | Fixed penalty for a failed or invalid edit | 4.5 |
| $J(\phi)$ | Expected reward | Eq. 9 |
| $\mathcal{B}$ | Batch of tasks | Eq. 11 |
| $S$ | Trajectories per task | Eq. 11, 12 |
| $\tau_i$, $\Delta W_i$, $\theta_{*,i}$, $R_i$ | Trajectory $i$ of a group and its update, edited model and reward | Eq. 12-14 |
| $\mu_R$, $\sigma_R$ | Mean and standard deviation of rewards in a group | Eq. 15 |
| $\epsilon$ | Stability constant | Eq. 15 |
| $A_i$ | Group-relative advantage | Eq. 15 |
| $a_{i,s}$, $h_{i,s}$ | $s$-th editor token of $\tau_i$ and its context | 4.6 |
| $|\tau_i|$ | Number of editor-generated tokens in $\tau_i$ | 4.6 |
| $\rho_{i,s}$ | Probability ratio | Eq. 17 |
| $\mathbb{D}_{i,s}$ | Per-token KL estimate | Eq. 17 |
| $\varepsilon_c$ | Clipping range | Eq. 18 |
| $\beta$ | KL penalty weight | Eq. 18 |
| $\mathcal{L}(\phi)$ | Final GRPO loss | Eq. 18 |
