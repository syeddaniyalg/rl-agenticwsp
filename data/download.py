import time
from pathlib import Path

import requests
from tqdm import tqdm

CHUNK_SIZE = 1 << 20
TIMEOUT = (10, 30)
ATTEMPTS = 5
WAIT_SECONDS = 5
NETWORK_ERRORS = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)


def download_file(url: str, path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    download_with_retries(url, partial, path.name)
    partial.replace(path)
    return path


def download_with_retries(url: str, partial: Path, name: str) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            fetch(url, partial, f"{name} [{attempt}/{ATTEMPTS}]")
            return
        except NETWORK_ERRORS as error:
            if attempt == ATTEMPTS:
                raise
            tqdm.write(f"{name}: {type(error).__name__}, retrying in {WAIT_SECONDS}s")
            time.sleep(WAIT_SECONDS)


def fetch(url: str, partial: Path, description: str) -> None:
    with tqdm(unit="B", unit_scale=True, desc=description) as bar:
        with requests.get(url, stream=True, timeout=TIMEOUT) as response:
            response.raise_for_status()
            bar.reset(total=int(response.headers.get("content-length", 0)) or None)
            with partial.open("wb") as file:
                for chunk in response.iter_content(CHUNK_SIZE):
                    file.write(chunk)
                    bar.update(len(chunk))
