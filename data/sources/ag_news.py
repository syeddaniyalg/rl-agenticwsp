import html
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from data.example import Example
from data.sources.base import DataSource

LABEL_NAMES = ("World", "Sports", "Business", "Sci/Tech")


class AgNews(DataSource):
    name = "ag_news"
    files = {
        "train.parquet": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet"
    }

    def parse(self, raw_dir: Path) -> list[Example]:
        frame = pd.read_parquet(raw_dir / "train.parquet")
        rows = zip(frame["text"], frame["label"])
        return [to_example(index, text, label) for index, (text, label) in enumerate(tqdm(rows, total=len(frame), desc="ag_news"))]


def clean_text(text: str) -> str:
    text = html.unescape(re.sub(r"(?<!&)#(\d+);", r"&#\1;", text))
    text = re.sub(r"<[^>]*>", " ", text)
    text = text.replace("\\$", "$").replace("\\", " ")
    return " ".join(text.split())


def to_example(index: int, text: str, label: int) -> Example:
    return Example(id=f"ag_news-train-{index}", text=clean_text(text), label=LABEL_NAMES[label])
