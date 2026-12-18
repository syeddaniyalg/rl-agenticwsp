import argparse
from pathlib import Path

from common.config import load_config
from models.download import download_model
from models.spec import load_specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the model checkpoints.")
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    root = args.root or Path(config["root"])
    specs = load_specs(config)
    for name in args.models or list(specs):
        path = download_model(specs[name], root)
        print(f"{name} ({specs[name].role}): {path}")


if __name__ == "__main__":
    main()
