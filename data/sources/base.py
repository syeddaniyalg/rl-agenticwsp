from pathlib import Path

from data.download import download_file
from data.example import Example, write_examples


class DataSource:
    name: str = ""
    files: dict[str, str] = {}

    def parse(self, raw_dir: Path) -> list[Example]:
        raise NotImplementedError

    def raw_dir(self, root: Path) -> Path:
        return root / self.name / "raw"

    def examples_path(self, root: Path) -> Path:
        return root / self.name / "examples.jsonl"

    def download(self, root: Path) -> None:
        for file_name, url in self.files.items():
            download_file(url, self.raw_dir(root) / file_name)

    def prepare(self, root: Path, overwrite: bool = False) -> Path:
        if self.examples_path(root).exists() and not overwrite:
            return self.examples_path(root)
        self.download(root)
        examples = self.parse(self.raw_dir(root))
        write_examples(self.examples_path(root), examples)
        return self.examples_path(root)
