from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from random import Random

from tqdm import tqdm

from common.seed import make_rng
from data.codes import sample_codes
from data.example import Example
from data.task import Task, TaskExample


@dataclass(frozen=True)
class TaskSpec:
    source: str
    split: str
    k_set: list[int]
    shots: int
    held_out: int
    code_length: int


class TaskBuilder:
    def __init__(self, examples: list[Example], classes: list[str], forbidden: set[str], spec: TaskSpec):
        self.by_label = group_by_label(examples)
        self.classes = classes
        self.forbidden = forbidden
        self.spec = spec

    def build(self, task_id: str, rng: Random) -> Task:
        k = rng.choice(self.spec.k_set)
        labels = rng.sample(self.classes, k)
        codes = dict(zip(labels, sample_codes(rng, k, self.spec.code_length, self.forbidden)))
        few_shot, held_out = [], []
        for label in labels:
            chosen = rng.sample(self.by_label[label], self.spec.shots + self.spec.held_out)
            few_shot += [to_task_example(example, codes[label]) for example in chosen[: self.spec.shots]]
            held_out += [to_task_example(example, codes[label]) for example in chosen[self.spec.shots :]]
        rng.shuffle(few_shot)
        rng.shuffle(held_out)
        return Task(task_id, self.spec.source, self.spec.split, codes, few_shot, held_out)


def group_by_label(examples: list[Example]) -> dict[str, list[Example]]:
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.label].append(example)
    return dict(groups)


def to_task_example(example: Example, code: str) -> TaskExample:
    return TaskExample(id=example.id, text=example.text, label=example.label, code=code)


def build_task_set(builder: TaskBuilder, name: str, size: int) -> list[Task]:
    return [builder.build(f"{name}-{index}", make_rng(name, index)) for index in tqdm(range(size), desc=name)]


def task_stream(builder: TaskBuilder, name: str) -> Iterator[Task]:
    for index in count():
        yield builder.build(f"{name}-{index}", make_rng(name, index))
