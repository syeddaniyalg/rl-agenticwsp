# Runtime

All stages, including the smoke test, run on Kaggle (2× T4, 16 GB each) as background runs.

## Running

- Thin notebooks clone the repository and run the scripts.
- Models and datasets are downloaded at run time. Caches stay outside `/kaggle/working`.
- Anything not directly downloadable comes from `/kaggle/input/{username}/{name}`.
- One script starts two processes: the kernel server on GPU 1 and the editor with the training loop on GPU 0. If one fails, the other saves its state and stops.

## Output and Resume

- Only `/kaggle/working` is retrieved, at the end of a run (success or failure).
- Each session is limited to 12 hours. The training phase is planned to fit one session. Checkpoints keep the progress of any run that exceeds it.
- A later run attaches the previous run's output as input and resumes from its last checkpoint.

## Output Layout

```
/kaggle/working/runs/{run_name}/
  config.yaml        exact config used
  env.json           library versions, GPUs, seed, git commit
  checkpoints/
    last/            LoRA adapter, optimizer, step, RNG states, sampler state
    best/            best checkpoint by periodic ΔAcc
  logs/
    train.jsonl      per-step metrics
    eval.jsonl       periodic evaluation results
    console.log      copy of the console output
  episodes/          sample of full episode transcripts, compressed
  results/           final evaluation tables
```

Logs carry enough detail for later analysis. Further details are decided per module.
