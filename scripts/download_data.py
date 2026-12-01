import argparse
from pathlib import Path

from common.config import load_config
from data.sources import get_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare the datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    root = args.root or Path(config["root"])
    for name in args.sources or config["sources"]:
        path = get_source(name).prepare(root, args.overwrite)
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
