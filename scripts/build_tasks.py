import argparse
import json
from pathlib import Path

from common.config import load_config
from data.loading import load_builder, load_examples, load_pools
from data.task import write_tasks
from data.tasks import build_task_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the fixed task sets.")
    parser.add_argument("--config", type=Path, default=Path("configs/tasks.yaml"))
    return parser.parse_args()


def write_pools(config: dict, output: Path) -> None:
    sources = {entry["source"] for entry in config["task_sets"]} | {config["meta_train"]["source"]}
    for source in sorted(sources):
        pools = load_pools(config, source, load_examples(config, source))
        path = output / f"{source}_classes.json"
        path.write_text(json.dumps(pools, indent=2), encoding="utf-8")
        print(f"{source}: {', '.join(f'{split} {len(classes)}' for split, classes in pools.items())} classes")


def write_task_sets(config: dict, output: Path) -> None:
    for entry in config["task_sets"]:
        builder = load_builder(config, entry["source"], entry["split"], entry["k_set"])
        tasks = build_task_set(builder, entry["name"], entry["size"])
        write_tasks(output / f"{entry['name']}.jsonl", tasks)
        print(f"{entry['name']}: {len(tasks)} tasks")


def main() -> None:
    config = load_config(parse_args().config)
    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    write_pools(config, output)
    write_task_sets(config, output)


if __name__ == "__main__":
    main()
