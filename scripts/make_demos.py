import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from itertools import islice
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from tqdm import tqdm

from agent.episode import GroupResult, rollout_settings
from common.config import load_config
from common.seed import make_rng
from data.loading import load_builder
from data.task import read_tasks
from data.tasks import task_stream
from demos.policy import Variant, scripted_replies
from demos.runner import ScriptedRunner, tokenizer_editor
from kernel.client import start_local_kernel
from models.spec import load_specs

SCORE_KEYS = ("valid", "failure", "reward", "loss", "accuracy", "support_loss", "support_accuracy", "edit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the scripted editing policy through the kernel and save the episodes as demonstrations.")
    parser.add_argument("--config", type=Path, default=Path("configs/warmup.yaml"))
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--kernel-dtype", default=None)
    parser.add_argument("--summary", action="store_true", help="Only summarize an existing demonstration file.")
    parser.add_argument("--task-set", default=None, help="Run the recipe on a fixed task set, such as clinc150_meta_test, instead of the warm-up stream.")
    parser.add_argument("--output", type=Path, default=None, help="Output file. Default: the demos path in the config.")
    parser.add_argument("--agent-config", type=Path, default=None, help="Agent configuration. Default: the one in the config.")
    parser.add_argument("--scale", choices=["layer_output", "down_proj_output"], default="layer_output", help="Norm that sets the size of the edit.")
    parser.add_argument("--factors", type=float, nargs="+", default=None, help="Scale factors to search. Default: the factors in the config.")
    return parser.parse_args()


def warmup_tasks(config: dict, count: int) -> list:
    tasks_config = load_config(Path(config["tasks_config"]))
    entry = tasks_config["meta_train"]
    builder = load_builder(tasks_config, entry["source"], entry["split"], entry["k_set"])
    return list(islice(task_stream(builder, config["task_stream"]), count))


def fixed_tasks(config: dict, name: str, count: int) -> list:
    tasks_config = load_config(Path(config["tasks_config"]))
    return read_tasks(Path(tasks_config["output_root"]) / f"{name}.jsonl")[:count]


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def group_record(result: GroupResult, variants: list[Variant], k: int) -> dict:
    sessions = []
    for trajectory, variant in zip(result.trajectories, variants):
        score = result.scores["sessions"][trajectory.session]
        sessions.append({**trajectory.summary(), "layer": variant.layer, **{key: score.get(key) for key in SCORE_KEYS},
                         "ids": trajectory.ids, "mask": trajectory.mask, "turns": [asdict(turn) for turn in trajectory.turns]})
    return {"task": result.task_id, "k": k, "seconds": result.seconds, "base": result.scores["base"], "sessions": sessions}


def accuracy_change(record: dict, session: dict) -> float:
    return session["accuracy"] - record["base"]["accuracy"]


def layer_summary(records: list[dict]) -> dict:
    by_layer = defaultdict(list)
    for record in records:
        for session in record["sessions"]:
            if session["valid"]:
                by_layer[session["layer"]].append((session["reward"], accuracy_change(record, session)))
    return {layer: {"episodes": len(rows), "positive_share": sum(r > 0 for r, _ in rows) / len(rows),
                    "mean_reward": statistics.mean(r for r, _ in rows), "mean_accuracy_change": statistics.mean(a for _, a in rows)}
            for layer, rows in sorted(by_layer.items())}


def summarize(records: list[dict]) -> dict:
    sessions = [(record, session) for record in records for session in record["sessions"]]
    valid = [(record, session) for record, session in sessions if session["valid"]]
    best = [max(accuracy_change(record, session) for session in record["sessions"] if session["valid"])
            for record in records if any(session["valid"] for session in record["sessions"])]
    return {
        "tasks": len(records),
        "episodes": len(sessions),
        "valid_edit_rate": len(valid) / max(len(sessions), 1),
        "positive_reward_share": sum(session["reward"] > 0 for _, session in valid) / max(len(valid), 1),
        "mean_accuracy_change": statistics.mean(accuracy_change(r, s) for r, s in valid) if valid else None,
        "mean_best_accuracy_change_per_task": statistics.mean(best) if best else None,
        "tasks_with_a_positive_episode": sum(any(s["valid"] and s["reward"] > 0 for s in record["sessions"]) for record in records),
        "mean_tokens": statistics.mean(session["tokens"] for _, session in sessions) if sessions else None,
        "mean_group_seconds": statistics.mean(record["seconds"] for record in records) if records else None,
        "by_layer": layer_summary(records),
    }


def live_metrics(records: list[dict]) -> dict:
    summary = summarize(records)
    return {"positive": f"{summary['positive_reward_share']:.2f}", "d_acc": f"{summary['mean_accuracy_change'] or 0:.3f}",
            "group_s": f"{summary['mean_group_seconds']:.0f}"}


def run(args: argparse.Namespace, config: dict, records: list[dict], output: Path) -> list[dict]:
    done = {record["task"] for record in records}
    pool = fixed_tasks(config, args.task_set, args.tasks) if args.task_set else warmup_tasks(config, args.tasks)
    tasks = [task for task in pool if task.id not in done]
    if not tasks:
        return records
    agent = load_config(args.agent_config or Path(config["agent_config"]))
    models = load_config(Path(agent["models_config"]))
    spec = load_specs(models)[agent["editor"]]
    variants = [Variant(layer, tuple(args.factors or config["factors"]), args.scale) for layer in config["layers"]]
    client = start_local_kernel(Path(agent["kernel_config"]), ["--dtype", args.kernel_dtype] if args.kernel_dtype else [])
    try:
        runner = ScriptedRunner(tokenizer_editor(spec.local_dir(Path(models["root"]))), client, rollout_settings(agent))
        with tqdm(tasks, desc="demo groups") as bar:
            for task in bar:
                rng = make_rng("warmup", task.id)
                replies = [scripted_replies(task, variant, rng) for variant in variants]
                record = group_record(runner.run_scripted(task, replies), variants, task.k)
                with output.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, default=str) + "\n")
                records.append(record)
                bar.set_postfix(live_metrics(records))
    finally:
        client.shutdown()
    return records


def print_summary(summary: dict, path: Path) -> None:
    print("\nsummary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary saved to {path}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    config = load_config(args.config)
    output = args.output or Path(config["demos"])
    output.parent.mkdir(parents=True, exist_ok=True)
    records = read_records(output)
    if not args.summary:
        start = time.perf_counter()
        records = run(args, config, records, output)
        print(f"finished in {(time.perf_counter() - start) / 60:.1f} min")
    print_summary(summarize(records), output.with_name(output.stem + "_summary.json"))


if __name__ == "__main__":
    main()
