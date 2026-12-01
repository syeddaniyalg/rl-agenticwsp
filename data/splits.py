from random import Random

from data.example import Example

ALL_CLASSES_SPLIT = "test"


def split_groups(groups: list[str], sizes: dict[str, int], rng: Random) -> dict[str, list[str]]:
    shuffled = sorted(groups)
    rng.shuffle(shuffled)
    splits, start = {}, 0
    for split, size in sizes.items():
        splits[split] = sorted(shuffled[start : start + size])
        start += size
    return splits


def class_pools(examples: list[Example], sizes: dict[str, int] | None, rng: Random) -> dict[str, list[str]]:
    if not sizes:
        return {ALL_CLASSES_SPLIT: sorted({example.label for example in examples})}
    group_of = {example.label: example.group for example in examples}
    groups = split_groups(sorted(set(group_of.values())), sizes, rng)
    return {split: sorted(label for label, group in group_of.items() if group in members) for split, members in groups.items()}
