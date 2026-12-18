import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskExample:
    id: str
    text: str
    label: str
    code: str


@dataclass(frozen=True)
class Task:
    id: str
    source: str
    split: str
    codes: dict[str, str]
    few_shot: list[TaskExample]
    held_out: list[TaskExample]

    @property
    def k(self) -> int:
        return len(self.codes)


def task_from_dict(data: dict) -> Task:
    return Task(
        id=data["id"],
        source=data["source"],
        split=data["split"],
        codes=data["codes"],
        few_shot=[TaskExample(**item) for item in data["few_shot"]],
        held_out=[TaskExample(**item) for item in data["held_out"]],
    )


def write_tasks(path: Path, tasks: list[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for task in tasks:
            file.write(json.dumps(asdict(task), ensure_ascii=False) + "\n")


def read_tasks(path: Path) -> list[Task]:
    with path.open(encoding="utf-8") as file:
        return [task_from_dict(json.loads(line)) for line in file]
