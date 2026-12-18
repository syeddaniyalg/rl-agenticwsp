import shutil
from pathlib import Path

import torch

from editor.model import Editor, save_adapter

STATE_FILE = "state.pt"


def staging_folder(folder: Path) -> Path:
    return folder.with_name(folder.name + ".tmp")


def save_checkpoint(editor: Editor, state: dict, folder: Path) -> None:
    staging = staging_folder(folder)
    shutil.rmtree(staging, ignore_errors=True)
    save_adapter(editor, staging / "adapter")
    torch.save({**state, "rng": rng_state()}, staging / STATE_FILE)
    shutil.rmtree(folder, ignore_errors=True)
    staging.rename(folder)


def finish_interrupted_save(folder: Path) -> None:
    staging = staging_folder(folder)
    if not (folder / STATE_FILE).exists() and (staging / STATE_FILE).exists():
        shutil.rmtree(folder, ignore_errors=True)
        staging.rename(folder)


def load_checkpoint(folder: Path) -> dict | None:
    finish_interrupted_save(folder)
    path = folder / STATE_FILE
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    restore_rng(state.get("rng") or {"cpu": state["cpu_rng"], "cuda": state.get("cuda_rng")})
    return state


def rng_state() -> dict:
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(rng: dict) -> None:
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"] is not None and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(rng["cuda"])
