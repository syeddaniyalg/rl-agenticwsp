# Objective

Proposal Sections 4.4 to 4.6 (PDF pages 4-5), Equations 5 to 18.

## Non-Differentiability (Section 4.4)

The held-out loss depends on the editor only through this pipeline (Equation 5):

$$\phi \xrightarrow{\text{sample}} \tau \xrightarrow{K} \Delta W \xrightarrow{+\theta} \theta_* \xrightarrow{f_{\theta_*}} Y' \xrightarrow{D_{ho}} \mathcal{L}_{CE}$$

The chain rule would give (Equation 6):

$$\frac{\partial \mathcal{L}_{CE}}{\partial \phi} = \frac{\partial \mathcal{L}_{CE}}{\partial \theta_*} \frac{\partial \theta_*}{\partial \Delta W} \frac{\partial \Delta W}{\partial \tau} \frac{\partial \tau}{\partial \phi}$$

The first two factors are well defined. $\tau$ is a sequence of sampled tokens, and $\Delta W$ comes from executing the code in $\tau$, so $\partial \Delta W / \partial \tau$ is undefined. Gradients cannot pass from the loss to the editor.

## Reward (Section 4.5)

Held-out cross-entropy of the preferred responses (Equation 7):

$$\mathcal{L}_{CE}(\theta; D_{ho}) = -\frac{1}{M} \sum_{j=1}^{M} \frac{1}{|Y^*_j|} \sum_{t=1}^{|Y^*_j|} \log p_\theta\big(y^*_{j,t} \mid X_j,\ y^*_{j,<t}\big)$$

Reward as the improvement from base to edited model (Equation 8):

$$R(\tau) = \mathcal{L}_{CE}(\theta; D_{ho}) - \mathcal{L}_{CE}(\theta_*; D_{ho})$$

- $R(\tau) > 0$ means the edit made the preferred responses more likely than under the base model.
- A program that fails or produces no valid edit gets a fixed penalty $R(\tau) = R_{fail}$.

## Policy-Gradient Objective (Section 4.5)

Objective (Equation 9):

$$J(\phi) = \mathbb{E}_{\mathcal{T}}\ \mathbb{E}_{\tau \sim \pi_\phi}\big[R(\tau)\big]$$

Log-derivative form (Equation 10):

$$\nabla_\phi J(\phi) = \mathbb{E}_{\mathcal{T}}\ \mathbb{E}_{\tau \sim \pi_\phi}\big[R(\tau)\ \nabla_\phi \log \pi_\phi(\tau)\big], \qquad \log \pi_\phi(\tau) = \sum_{k=1}^{H} \log \pi_\phi(a_k \mid h_k)$$

Monte Carlo estimate over a batch $\mathcal{B}$ of tasks and $S$ trajectories per task (Equation 11):

$$\nabla_\phi J(\phi) \approx \frac{1}{|\mathcal{B}|} \sum_{\mathcal{T} \in \mathcal{B}} \frac{1}{S} \sum_{i=1}^{S} R(\tau_i)\ \nabla_\phi \log \pi_\phi(\tau_i), \qquad \tau_i \sim \pi_\phi$$

- Only the editor's token probabilities are differentiated (standard LLM backpropagation).
- The kernel execution that produces $\theta_*$, and so the reward, is never differentiated.
- Observation tokens produced by $K$ are excluded from the loss.

## GRPO (Section 4.6)

**Motivation.** The raw reward has no absolute meaning and its scale differs between tasks. A trajectory is therefore judged relative to the other trajectories sampled for the same task.

**Group of trajectories** (Equations 12 to 14). For one task, sample $S$ trajectories $\tau_i \sim \pi_{\phi_{old}}$ from the same $\theta$ and the same few-shot triples. Each produces $\Delta W_i$, applied to a fresh copy of $\theta$:

$$\theta_{*,i} = \theta + \Delta W_i, \qquad R_i = \mathcal{L}_{CE}(\theta; D_{ho}) - \mathcal{L}_{CE}(\theta_{*,i}; D_{ho})$$

A failed trajectory gets $R_i = R_{fail}$ and stays in the group.

**Relative advantage** (Equation 15):

$$A_i = \frac{R_i - \mu_R}{\sigma_R + \epsilon}, \qquad \mu_R = \frac{1}{S}\sum_{i=1}^{S} R_i, \qquad \sigma_R = \sqrt{\frac{1}{S}\sum_{i=1}^{S} (R_i - \mu_R)^2}$$

$A_i > 0$ means edit $i$ improved the held-out loss more than the group average. Normalizing within each task makes advantages comparable across tasks. The estimator becomes Equation 11 with $R(\tau_i)$ replaced by $A_i$ (Equation 16).

**Ratio and KL estimate** (Equation 17). For the $s$-th editor token $a_{i,s}$ with context $h_{i,s}$, and $\pi_{ref}$ the initial editor:

$$\rho_{i,s} = \frac{\pi_\phi(a_{i,s} \mid h_{i,s})}{\pi_{\phi_{old}}(a_{i,s} \mid h_{i,s})}, \qquad \mathbb{D}_{i,s} = \frac{\pi_{ref}(a_{i,s} \mid h_{i,s})}{\pi_\phi(a_{i,s} \mid h_{i,s})} - \log \frac{\pi_{ref}(a_{i,s} \mid h_{i,s})}{\pi_\phi(a_{i,s} \mid h_{i,s})} - 1$$

**Final loss** (Equation 18), with $|\tau_i|$ the number of editor-generated tokens:

$$\mathcal{L}(\phi) = -\frac{1}{|\mathcal{B}|} \sum_{\mathcal{T} \in \mathcal{B}} \frac{1}{S} \sum_{i=1}^{S} \frac{1}{|\tau_i|} \sum_{s=1}^{|\tau_i|} \Big[ \min\big(\rho_{i,s} A_i,\ \mathrm{clip}(\rho_{i,s}, 1-\varepsilon_c, 1+\varepsilon_c) A_i\big) - \beta\, \mathbb{D}_{i,s} \Big]$$

- $\varepsilon_c$ is the clipping range and $\beta$ weights the KL penalty.
- Minimizing $\mathcal{L}(\phi)$ raises the probability of tokens in trajectories with $A_i > 0$ and lowers it for $A_i < 0$.
- No gradient passes through $K$ or the edited models, and no ground-truth $\Delta W^*$ is needed.

## Hyperparameters Introduced Here

| Symbol | Meaning | Value in proposal |
|---|---|---|
| $S$ | Trajectories per task (group size) | Not given |
| $|\mathcal{B}|$ | Tasks per batch | Not given |
| $R_{fail}$ | Penalty for a failed or invalid edit | Not given |
| $\epsilon$ | Numerical stability constant in $A_i$ | Not given |
| $\varepsilon_c$ | Clipping range | Not given |
| $\beta$ | KL penalty weight | Not given |
