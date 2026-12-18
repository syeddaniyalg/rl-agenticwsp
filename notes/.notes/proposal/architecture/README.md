# Architecture

Proposal Section 3 and Figure 1 (PDF page 2).

## Components

| Component | Symbol | Trained | Role |
|---|---|---|---|
| Few-shot data | $D_{fs}$ | - | Examples $(X_i, Y^*_i)$ given to the base model and then to the editor |
| Base model | $\theta$ | No | The model being edited; produces base responses $Y_i$ |
| Editor | $\phi$ | Yes (only this) | Agentic LLM that reads $(X_i, Y^*_i, Y_i)$ and acts through the kernel |
| Python kernel | $K$ over $\mathcal{K}$ | No | Executes the editor's actions $a_k$, returns observations $o_k$, builds and applies $\Delta W$ |
| Edited model | $\theta_* = \theta + \Delta W$ | No | Result of the episode |
| Held-out data | $D_{ho}$ | - | Used only to score $\theta$ and $\theta_*$ |
| Held-out loss | $\mathcal{L}_{CE}(\theta), \mathcal{L}_{CE}(\theta_*)$ | - | Cross-entropy of both models on $D_{ho}$ |
| Reward | $R_i$ | - | Improvement in held-out cross-entropy |
| GRPO | $A_i$ over $S$ samples | - | Turns rewards of $S$ trajectories into relative advantages that update $\phi$ |

## Flow

1. $X_i$ from $D_{fs}$ passes through $\theta$, giving $Y_i$.
2. The editor receives $(X_i, Y^*_i, Y_i)$.
3. The editor emits actions $a_k$ to the kernel and receives observations $o_k$.
4. The kernel applies $\Delta W$, giving $\theta_*$.
5. $D_{ho}$ passes through both $\theta$ and $\theta_*$. The difference in cross-entropy gives $R_i$.
6. GRPO converts the rewards of $S$ trajectories into advantages $A_i$ and updates only $\phi$.

## Who Sees What

| Data | Editor | Kernel functions | Reward computation |
|---|---|---|---|
| $D_{fs}$ triples $(X_i, Y^*_i, Y_i)$ | Yes | Yes (through `evaluate_support`) | Optional check only |
| $D_{ho}$ | Never | Never | Yes |

Details of the environment and the objective are in [Methodology](../methodology/README.md).
