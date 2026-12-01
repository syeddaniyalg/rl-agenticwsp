from pathlib import Path

from common.seed import make_rng
from data.codes import forbidden_codes
from data.example import Example, read_examples
from data.sources import get_source
from data.splits import class_pools
from data.tasks import TaskBuilder, TaskSpec


def load_examples(config: dict, source: str) -> list[Example]:
    return read_examples(get_source(source).examples_path(Path(config["data_root"])))


def load_pools(config: dict, source: str, examples: list[Example]) -> dict[str, list[str]]:
    return class_pools(examples, config["splits"].get(source), make_rng("splits", source))


def load_builder(config: dict, source: str, split: str, k_set: list[int]) -> TaskBuilder:
    examples = load_examples(config, source)
    pools = load_pools(config, source, examples)
    forbidden = forbidden_codes([example.text for example in examples], config["code_length"])
    spec = TaskSpec(source, split, k_set, config["shots"], config["held_out"], config["code_length"])
    return TaskBuilder(examples, pools[split], forbidden, spec)
