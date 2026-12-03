# Data

- **Datasets:** CLINC150 (training and in-domain evaluation), AG News and TREC (out-of-domain evaluation).
- **K:** sampled for each task from a fixed set, {3, 4, 5, 6}. AG News uses K = 4.
- **Shots per class:** 2 few-shot and 10 held-out examples per class, so N = 2K and M = 10K. Sampled per class.
- **Codes:** random 3-letter codes, new for each task, from one generator for all datasets. First tokens are distinct within a task.
- **CLINC150 splits:** meta-train and meta-test (training and periodic evaluation), and test (final evaluation only). The split is by domain, so test intents come from domains never seen in training. The out-of-scope label is dropped.
- **TREC:** all 6 coarse classes (K = 6). The class with the fewest examples must have at least 12 (2 + 10). The counts are checked in the smoke test.
- **AG News and TREC:** drawn from their train splits, since they are never used for training.
- **Meta-test and test sets:** fixed task sets, the same for every compared method.
- **Seed:** one fixed seed (42) for the whole project.
