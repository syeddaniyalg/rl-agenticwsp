import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

from compare_methods import ALPHA, RESAMPLES, bootstrap_means, bootstrap_p_value, holm, holm_levels, mean_interval, percentile
from locality import CHANGE_KEYS, read_jsonl, usable

LOCALITY_KEYS = CHANGE_KEYS[1:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the locality of edits across methods, paired by task.")
    parser.add_argument("runs", nargs="+", help="name=path pairs of locality files; the first is the reference for paired differences.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def paired(reference: dict, other: dict, tasks: list[str], key: str, name: str) -> dict:
    differences = [other[task][key] - reference[task][key] for task in tasks]
    means = bootstrap_means(differences, "locality", name, key)
    return {**mean_interval(differences), "bootstrap_ci95": [percentile(means, ALPHA / 2), percentile(means, 1 - ALPHA / 2)],
            "p_value": bootstrap_p_value(means), "bootstrap_means": means}


def add_holm(differences: dict[tuple[str, str], dict]) -> None:
    p_values = {pair: value["p_value"] for pair, value in differences.items()}
    adjusted, levels = holm(p_values), holm_levels(p_values)
    for pair, value in differences.items():
        means = value.pop("bootstrap_means")
        value["p_holm"] = adjusted[pair]
        value["holm_ci"] = [percentile(means, levels[pair] / 2), percentile(means, 1 - levels[pair] / 2)]
        value["significant"] = adjusted[pair] < ALPHA


def show(value: dict) -> str:
    text = f"{value['mean']:+.4f} ± {value['ci95']:.4f}"
    if "p_holm" in value:
        low, high = value["bootstrap_ci95"]
        text += f", bootstrap [{low:+.4f}, {high:+.4f}], Holm p {value['p_holm']:.4f}" + (" *" if value["significant"] else "")
    return text


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    runs = {name: {record["task"]: record for record in usable(read_jsonl(Path(path)))} for name, path in (run.split("=", 1) for run in args.runs)}
    tasks = sorted(set.intersection(*(set(records) for records in runs.values())))
    if not tasks:
        raise SystemExit("The runs share no usable tasks.")
    reference = next(iter(runs))
    methods = {name: {key: mean_interval([records[task][key] for task in tasks]) for key in CHANGE_KEYS} for name, records in runs.items()}
    pairs = [(name, key) for name in list(runs)[1:] for key in LOCALITY_KEYS]
    differences = {(name, key): paired(runs[reference], runs[name], tasks, key, name) for name, key in tqdm(pairs, desc="paired bootstrap")}
    if differences:
        add_holm(differences)
    print(f"{len(tasks)} tasks with a valid, reproduced edit in every run; ± is a normal 95% interval")
    for name, values in methods.items():
        print(f"\n{name}")
        for key, value in values.items():
            print(f"  {key}: {show(value)}")
    print(f"\npaired bootstrap with {RESAMPLES} resamples; Holm correction over {len(pairs)} comparisons; * marks Holm p < {ALPHA}")
    for (name, key), value in differences.items():
        print(f"  {name} minus {reference}, {key}: {show(value)}")
    report = {"tasks": tasks, "methods": methods,
              "paired_vs_" + reference: {name: {key: differences[(name, key)] for key in LOCALITY_KEYS} for name in list(runs)[1:]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
