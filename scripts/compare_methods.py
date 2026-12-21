import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from tqdm import tqdm

from common.seed import make_rng

Z_95 = 1.96
RESAMPLES = 10_000
ALPHA = 0.05
PAIRED_KEYS = ("accuracy_change", "best_accuracy_change", "success_rate")
PRIMARY_KEY = "accuracy_change"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare editor runs on the same fixed tasks, paired by task.")
    parser.add_argument("runs", nargs="+", help="name=path pairs of rollout files; the first is the reference for paired differences.")
    parser.add_argument("--output", type=Path, default=Path("results/evaluation/comparison.json"))
    return parser.parse_args()


def read_records(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as file:
        return {record["task"]: record for record in map(json.loads, file) if record}


def accuracy_change(record: dict, session: dict) -> float:
    return session["accuracy"] - record["base"]["accuracy"] if session["valid"] else 0.0


def task_metrics(record: dict) -> dict:
    sessions = record["sessions"]
    valid = [session for session in sessions if session["valid"]]
    changes = [accuracy_change(record, session) for session in sessions]
    steps = sum(session["steps"] for session in sessions)
    return {
        "accuracy_change": statistics.mean(changes),
        "best_accuracy_change": max(changes),
        "valid_rate": len(valid) / len(sessions),
        "success_rate": sum(session["valid"] and session["reward"] > 0 for session in sessions) / len(sessions),
        "reward_of_valid_edits": statistics.mean(session["reward"] for session in valid) if valid else None,
        "relative_norm": statistics.mean(session["edit"]["relative_norm"] for session in valid) if valid else None,
        "edited_matrices": statistics.mean(session["edit"]["matrices"] for session in valid) if valid else None,
        "tool_calls": steps / len(sessions),
        "valid_code_rate": 1 - sum(session["errors"] for session in sessions) / max(steps, 1),
    }


def mean_interval(values: list[float]) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"mean": None, "ci95": None, "tasks": 0}
    spread = Z_95 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return {"mean": statistics.mean(values), "ci95": spread, "tasks": len(values)}


def summarize(per_task: dict[str, dict], tasks: list[str]) -> dict:
    return {key: mean_interval([per_task[task][key] for task in tasks]) for key in next(iter(per_task.values()))}


def bootstrap_means(values: list[float], *keys: object) -> list[float]:
    rng = make_rng("bootstrap", *keys)
    return sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(RESAMPLES))


def percentile(ordered: list[float], fraction: float) -> float:
    return ordered[min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))]


def bootstrap_p_value(means: list[float]) -> float:
    below = sum(mean <= 0 for mean in means) + 1
    above = sum(mean >= 0 for mean in means) + 1
    return min(1.0, 2 * min(below, above) / (len(means) + 1))


def paired(reference: dict[str, dict], other: dict[str, dict], tasks: list[str], key: str, name: str) -> dict:
    differences = [other[task][key] - reference[task][key] for task in tasks]
    means = bootstrap_means(differences, name, key)
    return {
        **mean_interval(differences),
        "bootstrap_ci95": [percentile(means, ALPHA / 2), percentile(means, 1 - ALPHA / 2)],
        "p_value": bootstrap_p_value(means),
        "bootstrap_means": means,
    }


def holm(p_values: dict[str, float]) -> dict[str, float]:
    order = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def holm_levels(p_values: dict[str, float]) -> dict[str, float]:
    order = sorted(p_values, key=p_values.get)
    return {name: ALPHA / (len(order) - rank) for rank, name in enumerate(order)}


def add_holm(differences: dict[str, dict]) -> None:
    primary = {name: difference[PRIMARY_KEY] for name, difference in differences.items()}
    p_values = {name: value["p_value"] for name, value in primary.items()}
    adjusted, levels = holm(p_values), holm_levels(p_values)
    for name, value in primary.items():
        means = value.pop("bootstrap_means")
        value["p_holm"] = adjusted[name]
        value["holm_ci"] = [percentile(means, levels[name] / 2), percentile(means, 1 - levels[name] / 2)]
        value["significant"] = adjusted[name] < ALPHA
    for difference in differences.values():
        for value in difference.values():
            value.pop("bootstrap_means", None)


def show(value: dict) -> str:
    if value["mean"] is None:
        return "n/a"
    text = f"{value['mean']:+.3f}" + (f" ± {value['ci95']:.3f}" if value["ci95"] is not None else "")
    if "bootstrap_ci95" in value:
        low, high = value["bootstrap_ci95"]
        text += f", bootstrap [{low:+.3f}, {high:+.3f}], p {value['p_value']:.4f}"
    if "p_holm" in value:
        low, high = value["holm_ci"]
        text += f", Holm p {value['p_holm']:.4f}, Holm interval [{low:+.3f}, {high:+.3f}]" + (" *" if value["significant"] else "")
    return text


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    runs = {name: read_records(Path(path)) for name, path in (run.split("=", 1) for run in args.runs)}
    tasks = sorted(set.intersection(*(set(records) for records in runs.values())))
    if not tasks:
        raise SystemExit("The runs share no tasks.")
    per_task = {name: {task: task_metrics(records[task]) for task in tasks} for name, records in runs.items()}
    reference = next(iter(per_task))
    report = {"tasks": tasks, "methods": {}, "paired_vs_" + reference: {}}
    print(f"{len(tasks)} shared tasks; ± is a 95% interval over tasks (normal approximation)\n")
    for name, metrics in per_task.items():
        report["methods"][name] = summarize(metrics, tasks)
        print(name)
        for key, value in report["methods"][name].items():
            print(f"  {key}: {show(value)}")
    differences = report["paired_vs_" + reference]
    others = list(per_task)[1:]
    for name in tqdm(others, desc="paired bootstrap", unit="method"):
        differences[name] = {key: paired(per_task[reference], per_task[name], tasks, key, name) for key in PAIRED_KEYS}
    if differences:
        add_holm(differences)
    print(f"\npaired bootstrap with {RESAMPLES} resamples; Holm correction over the {len(others)} {PRIMARY_KEY} comparisons; * marks Holm p < {ALPHA}")
    for name, difference in differences.items():
        print(f"\n{name} minus {reference}, paired by task")
        for key, value in difference.items():
            print(f"  {key}: {show(value)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
