import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common.config import load_config
from common.seed import SEED, make_rng
from data.loading import load_examples
from data.task import read_tasks
from kernel.server import KernelServer, load_target
from kernel.target import chunks
from training.reference_lora import examples_of, score_edits, task_codes, train_lora

SERVER_KEYS = ("cell_timeout", "output_limit", "sandbox_threads")
SCORE_KEYS = ("valid", "loss", "accuracy")
CHANGE_KEYS = ("accuracy_change", "general_loss_change", "unrelated_accuracy_change", "unrelated_loss_change")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure how much each edit changes the target outside its own task.")
    parser.add_argument("--config", type=Path, default=Path("configs/locality.yaml"))
    parser.add_argument("--method", required=True, help="A method name from the config, such as grpo_down_proj or lora_24.")
    parser.add_argument("--tasks", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shrink", type=float, default=1.0, help="Multiply each replayed edit by this factor before measuring it.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def task_set(config: dict, name: str, count: int) -> list:
    return read_tasks(Path(load_config(Path(config["tasks_config"]))["output_root"]) / f"{name}.jsonl")[:count]


def general_sequences(target, config: dict) -> list[list[int]]:
    examples = load_examples(load_config(Path(config["tasks_config"])), config["general_source"])
    texts = [example.text for example in make_rng("locality", "general").sample(examples, config["general_texts"])]
    return [target.token_ids(text)[:config["general_tokens"]] for text in texts]


def text_loss(target, sequences: list[list[int]], edits) -> float:
    total, count = 0.0, 0
    with target.using(edits):
        for chunk in chunks(sequences, target.batch_size):
            hidden = target.hidden(chunk)
            for row, sequence in enumerate(chunk):
                logits = target.adapter.logits(target.model, hidden[row, :len(sequence) - 1]).float()
                labels = torch.tensor(sequence[1:], device=target.device)
                total += float(F.cross_entropy(logits, labels, reduction="sum"))
                count += len(sequence) - 1
    return total / count


def unrelated_scores(target, tasks: list, edits) -> dict:
    results = [target.evaluate(task_codes(task), examples_of(task.held_out), edits) for task in tasks]
    return {"accuracy": statistics.mean(r["accuracy"] for r in results), "loss": statistics.mean(r["loss"] for r in results)}


def probe(target, probes: dict, edits) -> dict:
    unrelated = unrelated_scores(target, probes["unrelated"], edits)
    return {"general_loss": text_loss(target, probes["general"], edits), "unrelated_accuracy": unrelated["accuracy"], "unrelated_loss": unrelated["loss"]}


def replay(server: KernelServer, task, session: dict, shrink: float) -> tuple:
    server.start_episode(task_codes(task), examples_of(task.few_shot), 1)
    try:
        state = server.episode.sessions[0]
        for turn in session["turns"]:
            if turn["code"] is not None and not state.finished:
                server.execute(0, turn["code"])
        scores = server.score(examples_of(task.held_out))
        if shrink != 1.0 and scores["sessions"][0]["valid"]:
            recorded_loss = scores["sessions"][0]["loss"]
            state.edits.factors = {name: (u * shrink, v) for name, (u, v) in state.edits.factors.items()}
            scores = server.score(examples_of(task.held_out))
            scores["sessions"][0]["unshrunk_loss"] = recorded_loss
    finally:
        server.end_episode()
    return state.edits, scores["base"], scores["sessions"][0]


def retrain(target, task, chosen: dict, layers: list[int] | None) -> tuple:
    held_out = target.evaluate(task_codes(task), examples_of(task.held_out), None)
    base = {"loss": held_out["loss"], "accuracy": held_out["accuracy"]}
    generator = torch.Generator().manual_seed(SEED)
    edits = [edits for _, _, edits in train_lora(target, task, chosen["learning_rate"], [chosen["steps"]], generator, layers)][-1]
    return edits, base, score_edits(target, task, edits, base["loss"])


def matches(recorded: dict, replayed: dict, tolerance: float) -> bool:
    if recorded["valid"] != replayed["valid"]:
        return False
    return not recorded["valid"] or abs(recorded["loss"] - replayed.get("unshrunk_loss", replayed["loss"])) <= tolerance


def task_record(target, task, method: str, edits, base: dict, score: dict, recorded: dict, probes: dict, tolerance: float) -> dict:
    record = {"task": task.id, "method": method, "base": base, "recorded": {key: recorded.get(key) for key in SCORE_KEYS},
              "replay": {key: score.get(key) for key in SCORE_KEYS}, "edit": score["edit"],
              "replay_match": matches(recorded, score, tolerance)}
    if not score["valid"]:
        return {**record, **{key: None for key in CHANGE_KEYS}}
    after = probe(target, probes, edits)
    before = probes["base"]
    return {**record, "accuracy_change": score["accuracy"] - base["accuracy"],
            "general_loss_change": after["general_loss"] - before["general_loss"],
            "unrelated_accuracy_change": after["unrelated_accuracy"] - before["unrelated_accuracy"],
            "unrelated_loss_change": after["unrelated_loss"] - before["unrelated_loss"]}


def usable(records: list[dict]) -> list[dict]:
    return [record for record in records if record["replay_match"] and record["replay"]["valid"]]


def summarize(records: list[dict]) -> dict:
    kept = usable(records)
    means = {key: statistics.mean(record[key] for record in kept) if kept else None for key in CHANGE_KEYS}
    norms = [record["edit"]["relative_norm"] for record in kept]
    return {"tasks": len(records), "used": len(kept), "replay_mismatches": sum(not record["replay_match"] for record in records),
            "invalid_edits": sum(not record["replay"]["valid"] for record in records),
            "mean_relative_norm": statistics.mean(norms) if norms else None, **means}


def live_metrics(records: list[dict]) -> dict:
    summary = summarize(records)
    shown = {"match": f"{1 - summary['replay_mismatches'] / len(records):.2f}"}
    for key, label in zip(CHANGE_KEYS, ("d_acc", "d_general", "d_unrel_acc", "d_unrel_loss")):
        shown[label] = "n/a" if summary[key] is None else f"{summary[key]:+.3f}"
    return shown


def editor(config: dict, method: dict, target, shrink: float):
    if "lora_config" not in method:
        server = KernelServer(target, {key: load_config(Path(config["kernel_config"]))[key] for key in SERVER_KEYS})
        return lambda task, session: replay(server, task, session, shrink)
    if shrink != 1.0:
        raise ValueError("--shrink applies only to replayed edits, not to LoRA methods.")
    lora = load_config(Path(method["lora_config"]))
    summary = Path(lora["search_output"]).with_name(Path(lora["search_output"]).stem + "_summary.json")
    chosen = json.loads(summary.read_text(encoding="utf-8"))["chosen"]
    return lambda task, session: retrain(target, task, chosen, lora.get("layers"))


def run(args: argparse.Namespace, config: dict) -> list[dict]:
    method = config["methods"][args.method]
    recorded = {record["task"]: record["sessions"][0] for record in read_jsonl(Path(method["records"]))}
    records = read_jsonl(args.output)
    done = {record["task"] for record in records}
    tasks = [task for task in task_set(config, config["task_set"], args.tasks) if task.id not in done and task.id in recorded]
    if not tasks:
        return records
    target = load_target(load_config(Path(config["kernel_config"])))
    probes = {"general": general_sequences(target, config),
              "unrelated": task_set(config, config["unrelated_set"], config["unrelated_tasks"])}
    probes["base"] = probe(target, probes, None)
    make_edit = editor(config, method, target, args.shrink)
    with tqdm(tasks, desc=f"locality {args.method}") as bar:
        for task in bar:
            start = time.perf_counter()
            edits, base, score = make_edit(task, recorded[task.id])
            record = task_record(target, task, args.method, edits, base, score, recorded[task.id], probes, config["loss_tolerance"])
            record["seconds"] = time.perf_counter() - start
            append_record(args.output, record)
            records.append(record)
            bar.set_postfix(live_metrics(records))
            torch.cuda.empty_cache()
    return records


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    config = load_config(args.config)
    torch.manual_seed(SEED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = run(args, config)
    summary = summarize(records)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary saved to {summary_path}")


if __name__ == "__main__":
    main()
