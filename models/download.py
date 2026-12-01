from pathlib import Path

from huggingface_hub import snapshot_download

from models.spec import ModelSpec

ALLOWED_FILES = ["*.json", "*.jinja", "*.txt", "*.safetensors"]


def download_model(spec: ModelSpec, root: Path) -> Path:
    path = snapshot_download(
        repo_id=spec.repo_id,
        revision=spec.revision,
        local_dir=spec.local_dir(root),
        allow_patterns=ALLOWED_FILES,
    )
    return Path(path)
