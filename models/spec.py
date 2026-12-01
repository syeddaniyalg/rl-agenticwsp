from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    revision: str
    role: str
    settings: dict = field(default_factory=dict)

    def local_dir(self, root: Path) -> Path:
        return root / self.name


def load_specs(config: dict) -> dict[str, ModelSpec]:
    return {name: ModelSpec(name=name, **entry) for name, entry in config["models"].items()}
