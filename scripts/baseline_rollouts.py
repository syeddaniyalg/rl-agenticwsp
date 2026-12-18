import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from tqdm import tqdm

from agent.episode import EpisodeRunner, GroupResult, rollout_settings
from common.config import load_config
from data.loading import load_builder
from data.task import read_tasks
from data.tasks import task_stream
from editor.model import load_editor
from kernel.client import start_local_kernel
from models.spec import load_specs

SCORE_KEYS = ("valid", "failure", "reward", "loss", "accuracy", "support_loss", "support_accuracy", "edit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the untrained editor on meta-train tasks and record rewards.")
    parser.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    parser.add_argument("--tasks-config", type=Path, default=Path("configs/tasks.yaml"))
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--task-set", default=None, help="A fixed task set in the tasks output folder, such as clinc150_meta_test. Default: the meta-train stream.")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--kernel-dtype", default=None)
    parser.add_argument("--adapter", type=Path, default=None, help="A LoRA adapter to load into the editor, such as the warm-up adapter.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline/untrained.jsonl"))
    parser.add_argument("--summary", action="store_true", help="Only summarize an existing output file.")
    return parser.parse_args()


def meta_train_tasks(tasks_config: Path, count: int) -> list:
    config = load_config(tasks_config)
    entry = config["meta_train"]
    builder = load_builder(config, entry["source"], entry["split"], entry["k_set"])
    return list(islice(task_stream(builder, entry["name"]), count))


def fixed_tasks(tasks_config: Path, name: str, count: int) -> list:
    return read_tasks(Path(load_config(tasks_config)["output_root"]) / f"{name}.jsonl")[:count]


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def group_record(result: GroupResult, k: int) -> dict:
    sessions = []
    for trajectory in result.trajectories:
        score = result.scores["sessions"][trajectory.session]
        sessions.append({**trajectory.summary(), **{key: score.get(key) for key in SCORE_KEYS},
                         "turns": [asdict(turn) for turn in trajectory.turns]})
    return {"task": result.task_id, "k": k, "seconds": result.seconds, "base": result.scores["base"], "sessions": sessions}


def append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, default=str) + "\n")


def episode_values(record: dict) -> list:
    return [session["reward"] if session["valid"] else "fail" for session in record["sessions"]]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def reward_summary(rewards: list[float]) -> dict:
    if not rewards:
        return {}
    return {"mean": statistics.mean(rewards), "median": statistics.median(rewards), "min": min(rewards), "max": max(rewards),
            "p05": percentile(rewards, 0.05), "p95": percentile(rewards, 0.95), "positive_share": sum(r > 0 for r in rewards) / len(rewards)}


def summarize(records: list[dict]) -> dict:
    sessions = [session for record in records for session in record["sessions"]]
    valid = [session for session in sessions if session["valid"]]
    gains = [session["accuracy"] - record["base"]["accuracy"] for record in records for session in record["sessions"] if session["valid"]]
    return {
        "groups": len(records),
        "episodes": len(sessions),
        "valid_edit_rate": len(valid) / max(len(sessions), 1),
        "failures": dict(Counter(session["failure"] for session in sessions if not session["valid"])),
        "rewards_of_valid_edits": reward_summary([session["reward"] for session in valid]),
        "mean_accuracy_change_of_valid_edits": statistics.mean(gains) if gains else None,
        "groups_with_equal_rewards": sum(len(set(map(str, episode_values(record)))) == 1 for record in records),
        "groups_with_at_least_one_valid_edit": sum(any(session["valid"] for session in record["sessions"]) for record in records),
        "end_reasons": dict(Counter(session["end"] for session in sessions)),
        "mean_steps": statistics.mean(session["steps"] for session in sessions) if sessions else None,
        "mean_sampled_tokens": statistics.mean(session["sampled_tokens"] for session in sessions) if sessions else None,
        "mean_group_seconds": statistics.mean(record["seconds"] for record in records) if records else None,
    }


def print_summary(summary: dict, path: Path) -> None:
    print("\nsummary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary saved to {path}")


def live_metrics(records: list[dict]) -> dict:
    summary = summarize(records)
    rewards = summary["rewards_of_valid_edits"]
    return {"valid": f"{summary['valid_edit_rate']:.2f}", "reward": f"{rewards.get('mean', float('nan')):.3f}",
            "group_s": f"{summary['mean_group_seconds']:.0f}"}


def run(args: argparse.Namespace, records: list[dict]) -> list[dict]:
    done = {record["task"] for record in records}
    pool = fixed_tasks(args.tasks_config, args.task_set, args.tasks) if args.task_set else meta_train_tasks(args.tasks_config, args.tasks)
    tasks = [task for task in pool if task.id not in done]
    if not tasks:
        return records
    config = load_config(args.config)
    models = load_config(Path(config["models_config"]))
    spec = load_specs(models)[config["editor"]]
    client = start_local_kernel(Path(config["kernel_config"]), ["--dtype", args.kernel_dtype] if args.kernel_dtype else [])
    try:
        editor = load_editor(spec.local_dir(Path(models["root"])), spec.settings, config["device"], args.adapter)
        runner = EpisodeRunner(editor, client, rollout_settings(config))
        with tqdm(tasks, desc="groups") as bar:
            for task in bar:
                record = group_record(runner.run_group(task, args.sessions), task.k)
                append_record(args.output, record)
                records.append(record)
                bar.set_postfix(live_metrics(records))
                torch.cuda.empty_cache()
    finally:
        client.shutdown()
    return records


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = read_records(args.output)
    if not args.summary:
        start = time.perf_counter()
        records = run(args, records)
        print(f"finished in {(time.perf_counter() - start) / 3600:.2f} h")
    print_summary(summarize(records), args.output.with_name(args.output.stem + "_summary.json"))


if __name__ == "__main__":
    main()
