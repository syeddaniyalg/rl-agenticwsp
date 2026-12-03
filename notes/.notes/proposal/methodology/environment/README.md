# Environment

Proposal Sections 4.1 to 4.3 (PDF pages 2-3), Equations 1 to 4.

## Editor and Base Model (Section 4.1)

- The editor $\phi$ is an agentic LLM. Its trainable parameters define an autoregressive policy $\pi_\phi$.
- The base model $\theta$ is fixed and reset to its original weights in each episode. It defines a map $f_\theta$ from prompts to responses.
- The edited model is $\theta_* = \theta + \Delta W$, where $\Delta W$ is the update produced in the episode.

## Data (Equation 1)

For a task $\mathcal{T}$, prompts $X$ with preferred responses $Y^*$ are split into two disjoint parts:

$$D = \Big\{ \underbrace{(X_i, Y^*_i)_{i=1}^{N}}_{D_{fs}},\ \underbrace{(X_j, Y^*_j)_{j=1}^{M}}_{D_{ho}} \Big\}$$

- Base response: $Y = f_\theta(X)$. Edited response: $Y' = f_{\theta_*}(X)$.
- The few-shot prompts go through $\theta$ to give $Y_i = f_\theta(X_i)$. The editor receives the triples $(X_i, Y^*_i, Y_i)$.
- The editor never observes $D_{ho}$.
- After the edit, $D_{ho}$ goes through both $\theta$ and $\theta_*$. Their losses against $Y^*_j$ define the reward.
- Passing $D_{fs}$ through $\theta_*$ is optional, as a check. It is not part of the reward.

## Implicit Optimum (Equation 2)

$$\Delta W^* \in \arg\min_{\Delta W} \mathcal{L}_{CE}(\theta + \Delta W;\ D_{ho})$$

$\Delta W^*$ is neither known nor unique. It is never a supervision target. It only states what the editor implicitly searches for.

## Kernel and Action Space (Section 4.2)

- The kernel $K$ is a stateful, sandboxed Python/PyTorch (CUDA) runtime holding a working copy of $\theta$.
- Exposed functions (Equation 3):

$$\mathcal{K} = \{\texttt{inspect\_model}, \texttt{read\_weights}, \texttt{run\_target}, \texttt{evaluate\_support}, \texttt{apply\_edit}, \texttt{reset\_target}\}$$

- An action $a \in \mathcal{A}$ is a token sequence forming an executable program or tool call over $\mathcal{K}$ and PyTorch tensor operations. The action space is a set of programs, not numbers.
- The editor never writes $\Delta W$ as text. It writes code that builds and applies $\Delta W$, which avoids serializing large tensors into tokens.
- An observation is $o = K(a)$: for example a weight tensor, a statistic, or the support loss.
- History before step $k$: $h_k = (X_{fs}, a_1, o_1, \dots, a_{k-1}, o_{k-1})$.
- The episode ends when the editor emits `FINAL_EDIT` or reaches $H_{max}$ steps.
- Trajectory: $\tau = (a_1, o_1, \dots, a_H, o_H)$. The final kernel state defines (Equation 4):

$$\theta_* = K(\tau;\ \theta) = \theta + \Delta W$$

- Support examples may be used inside the kernel through `evaluate_support`. Held-out data is never exposed to the editor or to the kernel functions.

The concrete function signatures are in [Framework](../../experiments/framework/README.md).

## Episode Flow (Section 4.3)

1. Sample a task $\mathcal{T}$ and its data $D = D_{fs} \cup D_{ho}$. Reset the kernel to $\theta$.
2. Pass $D_{fs}$ through $\theta$ to get $Y_i = f_\theta(X_i)$. Give $(X_i, Y^*_i, Y_i)_{i=1}^{N}$ and the kernel instructions to the editor.
3. The editor generates $a_k \sim \pi_\phi(\cdot \mid h_k)$. The kernel executes each action and returns $o_k$.
4. On `FINAL_EDIT`, the kernel returns $\theta_* = \theta + \Delta W$. Optionally, $D_{fs}$ is passed through $\theta_*$ as a check.
5. Pass $D_{ho}$ through $\theta$ and $\theta_*$ to get $Y_j$ and $Y'_j$. Compute $\mathcal{L}_{CE}(\theta; D_{ho})$ and $\mathcal{L}_{CE}(\theta_*; D_{ho})$ and form $R(\tau)$.
6. Update $\phi$ using $R(\tau)$ and the recorded token log-probabilities of the editor's actions.
