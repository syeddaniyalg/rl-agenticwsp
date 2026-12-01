from pathlib import Path

from tqdm import tqdm

from data.example import Example
from data.sources.base import DataSource

BAD_BYTE = b"\xf0"


class Trec(DataSource):
    name = "trec"
    files = {"train_5500.label": "https://huggingface.co/datasets/SetFit/TREC-QC/resolve/main/train_5500.label"}

    def parse(self, raw_dir: Path) -> list[Example]:
        lines = (raw_dir / "train_5500.label").read_bytes().splitlines()
        return [to_example(index, line) for index, line in enumerate(tqdm(lines, desc="trec")) if line.strip()]


def to_example(index: int, line: bytes) -> Example:
    fine_label, _, text = line.replace(BAD_BYTE, b" ").strip().decode().partition(" ")
    return Example(id=f"trec-train-{index}", text=text, label=fine_label.split(":")[0])
