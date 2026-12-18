# Tasks

Proposal Section 5.2 (PDF page 6).

## Task Construction

Each task $\mathcal{T}$ is a small K-way classification problem built from a labeled source dataset:

1. Sample $K$ classes from the source dataset (for example, $K = 5$ intents).
2. Give each class a fixed arbitrary code, such as a short random string like `KXQ`.
3. Build each prompt $X$ from an instruction, the list of allowed codes, and one input text. The prompt does not say what the codes mean. $Y^*$ is the code of the true class.
4. Split the examples of the $K$ classes into $N$ few-shot examples ($D_{fs}$) and $M$ held-out examples ($D_{ho}$) with no overlap. Initial values: $N = 10$, $M = 50$.

## Example

From CLINC150, choose the intents `carry_on`, `balance`, `weather`, `alarm` and `translate`, and map `carry_on` to `KXQ`. The text "how many carry-ons can I take on a flight" then has $Y^* =$ `KXQ`.

## Why This Design

- The codes carry no meaning, so $\theta$ should perform near chance ($1/K$) before editing.
- The only source of the code mapping is the few-shot triples, which only the editor sees.
- The editor must turn that information into a weight edit so that $\theta_*$ gives the right codes on $D_{ho}$, which it never sees.
- Each new choice of classes or codes is a new task. Many tasks can be generated, so the editor can be trained on many and tested on unseen ones, and memorizing one mapping is not enough.
- Headroom check: measure the accuracy of $\theta$ before editing and keep only configurations where it is far from ceiling.
- The task is small, so the effect of an edit is easy to see.

## Datasets and Their Roles

The datasets are fixed (confirmed by the user).

| Dataset | Ref | Role |
|---|---|---|
| CLINC150 | [6] | Meta-train tasks, and in-domain meta-test tasks. Intents used for meta-test are never used in training. |
| AG News | [7] | Out-of-domain task family (news topics). |
| TREC | [8] | Second out-of-domain task family, with a different input type (questions). |

The proposal describes CLINC150 as 150 intents in 10 domains with 22,500 in-scope queries, and AG News as 4 classes (World, Sports, Business, Sci/Tech). These figures have not yet been checked against the dataset sources.
