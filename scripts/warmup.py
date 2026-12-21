import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from common.config import load_config
from common.seed import SEED, make_rng
from editor.model import load_editor, save_adapter
from models.spec import load_specs
from training.checkpoint import load_checkpoint, save_checkpoint
from training.sft import SftSettings, select_demos, split_by_task, train_sft, validation_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the editor LoRA on the scripted demonstrations.")
    parser.add_argument("--config", type=Path, default=Path("configs/warmup.yaml"))
    return parser.parse_args()


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sft_settings(config: dict) -> SftSettings:
    return SftSettings(**{key: config[key] for key in SftSettings.__dataclass_fields__})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config = load_config(parse_args().config)
    seed = config.get("seed", SEED)
    torch.manual_seed(seed)
    demos = select_demos(read_records(Path(config["demos"])), config["min_reward"], config["demos_per_task"],
                         make_rng("warmup-select", seed=seed))
    train, validation = split_by_task(demos, config["validation_fraction"], make_rng("warmup-split", seed=seed))
    print(f"demonstrations: {len(train)} train, {len(validation)} validation")
    print(f"layers of the selected demonstrations: {dict(sorted(Counter(demo.layer for demo in demos).items()))}")
    agent = load_config(Path(config["agent_config"]))
    models = load_config(Path(agent["models_config"]))
    spec = load_specs(models)[agent["editor"]]
    checkpoint = Path(config["checkpoint"])
    state = load_checkpoint(checkpoint)
    editor = load_editor(spec.local_dir(Path(models["root"])), spec.settings, agent["device"], checkpoint / "adapter" if state else None)
    start = time.perf_counter()
    earlier = state["seconds"] if state else 0.0
    before = state["validation_before"] if state else validation_loss(editor, validation)
    print(f"{'resuming after optimizer step ' + str(len(state['history'])) if state else 'starting'}; validation loss before: {before:.4f}")

    def save(progress: dict) -> None:
        save_checkpoint(editor, {**progress, "validation_before": before, "seconds": earlier + time.perf_counter() - start}, checkpoint)

    try:
        history = train_sft(editor, train, sft_settings(config), make_rng("warmup-order", seed=seed), state, save, config["checkpoint_every"])
    except KeyboardInterrupt:
        print(f"stopped; checkpoint saved in {checkpoint}. Run the same command to resume.")
        return
    after = validation_loss(editor, validation)
    print(f"validation loss after: {after:.4f}")
    output = Path(config["adapter"])
    save_adapter(editor, output)
    report = {"train": len(train), "validation": len(validation), "validation_loss_before": before,
              "validation_loss_after": after, "minutes": (earlier + time.perf_counter() - start) / 60, "history": history}
    (output / "warmup_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"adapter and report saved to {output}")


if __name__ == "__main__":
    main()
