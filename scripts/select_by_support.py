import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep, for each task, the valid session with the lowest support loss.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, nargs="+")
    return parser.parse_args()


def select(record: dict, layers: list[int] | None) -> dict:
    sessions = [session for session in record["sessions"] if layers is None or session["layer"] in layers]
    assert sessions, f"no session on layers {layers} in {record['task']}"
    record = {**record, "sessions": sessions}
    valid = [session for session in sessions if session["valid"] and session.get("support_loss") is not None]
    chosen = min(valid, key=lambda session: session["support_loss"]) if valid else record["sessions"][0]
    return {**record, "sessions": [chosen]}


def main() -> None:
    args = parse_args()
    with args.input.open(encoding="utf-8") as file:
        records = [select(json.loads(line), args.layers) for line in file if line.strip()]
    assert all(len(record["sessions"]) == 1 for record in records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    print(f"{len(records)} tasks written to {args.output}")


if __name__ == "__main__":
    main()
