import argparse
import ast
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from common.config import load_config
from demos.policy import DIRECTIONS, FINISH, SCALES, SEARCH, SETUP

NUMBER = re.compile(r"\d+(\.\d+)?")
CHOSEN_FACTOR = re.compile(r"chosen factor:\s*([0-9.]+)")
LAYER_NAME = re.compile(r"layers\.(\d+)\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure how closely editor episodes follow the scripted recipe.")
    parser.add_argument("runs", nargs="+", help="name=path pairs of rollout files.")
    parser.add_argument("--output", type=Path, default=Path("results/analysis/episode_behaviour.json"))
    return parser.parse_args()


def normalize(line: str) -> str:
    return NUMBER.sub("N", line.strip())


def template_lines(factors: list[float]) -> set[str]:
    filled = [SETUP.format(examples="[]", codes="[]"), DIRECTIONS.format(layer=0), SEARCH.format(factors=repr(factors)), FINISH, *SCALES.values()]
    return {normalize(line) for cell in filled for line in cell.splitlines() if line.strip()}


def is_data_line(line: str) -> bool:
    return line.strip().startswith(("examples =", "codes ="))


def turns_of(session: dict) -> list[dict]:
    turns = session["turns"]
    return ast.literal_eval(turns) if isinstance(turns, str) else turns


def novel_share(session: dict, template: set[str]) -> float:
    lines = [line for turn in turns_of(session) for line in (turn.get("code") or "").splitlines()
             if line.strip() and not is_data_line(line)]
    return sum(normalize(line) not in template for line in lines) / len(lines) if lines else 0.0


def edited_layers(session: dict) -> list[int]:
    names = (session.get("edit") or {}).get("effective_rank") or {}
    return sorted(int(match.group(1)) for name in names if (match := LAYER_NAME.search(name)))


def chosen_factor(session: dict) -> float | None:
    found = [CHOSEN_FACTOR.search(str(turn.get("observation", ""))) for turn in turns_of(session)]
    found = [match for match in found if match]
    return float(found[-1].group(1)) if found else None


def describe(records: list[dict], template: set[str]) -> dict:
    sessions = [session for record in records for session in record["sessions"]]
    valid = [session for session in sessions if session["valid"]]
    shares = [novel_share(session, template) for session in valid]
    layers = Counter(",".join(map(str, edited_layers(session))) or "none" for session in valid)
    factors = Counter(chosen_factor(session) for session in valid)
    return {
        "episodes": len(sessions),
        "valid": len(valid),
        "mean_novel_line_share_of_valid": statistics.mean(shares) if shares else None,
        "valid_fully_on_template": sum(share == 0 for share in shares) / len(shares) if shares else None,
        "valid_over_20pct_novel": sum(share > 0.2 for share in shares) / len(shares) if shares else None,
        "edited_layers": dict(layers.most_common()),
        "chosen_factor": {str(key): value for key, value in factors.most_common()},
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    template = template_lines(load_config(Path("configs/warmup.yaml"))["factors"])
    report = {}
    for name, path in (run.split("=", 1) for run in args.runs):
        with open(path, encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()]
        report[name] = describe(records, template)
        summary = report[name]
        print(f"{name}: {summary['valid']} valid of {summary['episodes']} episodes; in valid episodes: novel lines "
              f"{summary['mean_novel_line_share_of_valid']:.1%}, fully on template {summary['valid_fully_on_template']:.1%}, "
              f"over 20% novel {summary['valid_over_20pct_novel']:.1%}")
        print(f"  edited layers: {summary['edited_layers']}")
        print(f"  chosen factor: {summary['chosen_factor']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
