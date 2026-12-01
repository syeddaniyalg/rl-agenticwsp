import csv
import io
import zipfile
from pathlib import Path

from tqdm import tqdm

from data.example import Example
from data.sources.base import DataSource

IN_SCOPE_SPLITS = ("train", "val", "test")


class Clinc150(DataSource):
    name = "clinc150"
    files = {"clinc_oos.zip": "https://github.com/jereliu/datasets/raw/master/clinc_oos.zip"}

    def parse(self, raw_dir: Path) -> list[Example]:
        with zipfile.ZipFile(raw_dir / "clinc_oos.zip") as archive:
            return [example for split in IN_SCOPE_SPLITS for example in read_split(archive, split)]


def find_member(archive: zipfile.ZipFile, file_name: str) -> str:
    return next(name for name in archive.namelist() if Path(name).name == file_name)


def read_split(archive: zipfile.ZipFile, split: str) -> list[Example]:
    with archive.open(find_member(archive, f"{split}.csv")) as raw:
        rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8")))
    return [to_example(split, index, row) for index, row in enumerate(tqdm(rows, desc=f"clinc150 {split}"))]


def to_example(split: str, index: int, row: dict) -> Example:
    return Example(
        id=f"clinc150-{split}-{index}",
        text=row["text"],
        label=row["intent_name"],
        group=row["domain_name"],
    )
