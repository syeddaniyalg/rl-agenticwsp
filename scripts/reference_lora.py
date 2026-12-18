import argparse
import json
import os
import statistics
import sys
import time
from itertools import islice
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from tqdm import tqdm

from common.config import load_config
from common.seed import SEED
from data.loading import load_builder
from data.task import read_tasks
from data.tasks import task_stream
from kernel.server import load_target
from training.reference_lora import examples_of, score_edits, task_codes, train_lora


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Few-shot LoRA on the target: the normal-training reference for the editor.")
    parser.add_argument("--config", type=Path, default=Path("configs/reference_lora.yaml"))
    parser.add_argument("--search", action="store_true", help="Choose the learning rate and number of steps on meta-train tasks.")
    parser.add_argument("--task-set", default="clinc150_meta_test")
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation/reference_lora.jsonl"))
    parser.add_argument("--dtype", default=None)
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


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def base_scores(target, task) -> dict:
    result = target.evaluate(task_codes(task), examples_of(task.held_out), None)
    return {"loss": result["loss"], "accuracy": result["accuracy"]}


def search_record(target, task, config: dict) -> dict:
    base = base_scores(target, task)
    runs = []
    for learning_rate in config["learning_rates"]:
        generator = torch.Generator().manual_seed(SEED)
        for step, train_loss, edits in train_lora(target, task, learning_rate, config["checkpoints"], generator, config.get("layers")):
            held_out = target.evaluate(task_codes(task), examples_of(task.held_out), edits)
            runs.append({"learning_rate": learning_rate, "step": step, "train_loss": train_loss,
                         "loss": held_out["loss"], "accuracy": held_out["accuracy"]})
    return {"task": task.id, "k": task.k, "base": base, "runs": runs}


def choose(records: list[dict]) -> dict:
    grid = {}
    for record in records:
        for run in record["runs"]:
            grid.setdefault((run["learning_rate"], run["step"]), []).append((run["loss"], run["accuracy"] - record["base"]["accuracy"]))
    table = [{"learning_rate": rate, "steps": step, "held_out_loss": statistics.mean(loss for loss, _ in values),
              "accuracy_change": statistics.mean(change for _, change in values), "tasks": len(values)}
             for (rate, step), values in sorted(grid.items())]
    return {"chosen": max(table, key=lambda row: (row["accuracy_change"], -row["held_out_loss"])), "grid": table}


def run_search(target, config: dict, path: Path) -> None:
    records = read_records(path)
    done = {record["task"] for record in records}
    tasks = [task for task in meta_train_tasks(Path(config["tasks_config"]), config["search_tasks"]) if task.id not in done]
    with tqdm(tasks, desc="lora search") as bar:
        for task in bar:
            record = search_record(target, task, config)
            append_record(path, record)
            records.append(record)
            best = choose(records)["chosen"]
            bar.set_postfix(best_lr=f"{best['learning_rate']:.0e}", best_steps=best["steps"], loss=f"{best['held_out_loss']:.3f}")
    summary = choose(records)
    for row in summary["grid"]:
        print(f"  lr {row['learning_rate']:.0e}, {row['steps']:>3} steps: held-out loss {row['held_out_loss']:.4f}, accuracy change {row['accuracy_change']:+.3f}")
    print(f"chosen: learning rate {summary['chosen']['learning_rate']}, {summary['chosen']['steps']} steps")
    summary_path = path.with_name(path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved to {summary_path}")


def evaluation_record(target, task, chosen: dict, layers: list[int] | None) -> dict:
    start = time.perf_counter()
    base = base_scores(target, task)
    generator = torch.Generator().manual_seed(SEED)
    edits = [edits for _, _, edits in train_lora(target, task, chosen["learning_rate"], [chosen["steps"]], generator, layers)][-1]
    session = {"session": 0, **score_edits(target, task, edits, base["loss"])}
    return {"task": task.id, "k": task.k, "seconds": time.perf_counter() - start, "base": base,
            "learning_rate": chosen["learning_rate"], "train_steps": chosen["steps"], "sessions": [session]}


def run_evaluation(target, config: dict, args: argparse.Namespace) -> None:
    summary_path = Path(config["search_output"]).with_name(Path(config["search_output"]).stem + "_summary.json")
    if not summary_path.exists():
        raise SystemExit(f"{summary_path} not found. Run the search first with --search.")
    chosen = json.loads(summary_path.read_text(encoding="utf-8"))["chosen"]
    print(f"using learning rate {chosen['learning_rate']} and {chosen['steps']} steps from {summary_path}")
    records = read_records(args.output)
    done = {record["task"] for record in records}
    tasks = [task for task in fixed_tasks(Path(config["tasks_config"]), args.task_set, args.tasks) if task.id not in done]
    with tqdm(tasks, desc="lora evaluation") as bar:
        for task in bar:
            record = evaluation_record(target, task, chosen, config.get("layers"))
            append_record(args.output, record)
            records.append(record)
            changes = [r["sessions"][0]["accuracy"] - r["base"]["accuracy"] if r["sessions"][0]["valid"] else 0.0 for r in records]
            bar.set_postfix(d_acc=f"{statistics.mean(changes):+.3f}", task_s=f"{record['seconds']:.0f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    config = load_config(args.config)
    torch.manual_seed(SEED)
    target = load_target(load_config(Path(config["kernel_config"])), dtype=args.dtype)
    if args.search:
        run_search(target, config, Path(config["search_output"]))
    else:
        run_evaluation(target, config, args)


if __name__ == "__main__":
    main()
