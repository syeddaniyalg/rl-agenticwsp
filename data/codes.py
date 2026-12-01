import re
from random import Random

from tqdm import tqdm

CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"


def forbidden_codes(texts: list[str], length: int) -> set[str]:
    pattern = re.compile(f"(?=([{CONSONANTS}]{{{length}}}))")
    return {match for text in tqdm(texts, desc="scan codes") for match in pattern.findall(text)}


def sample_codes(rng: Random, count: int, length: int, forbidden: set[str]) -> list[str]:
    codes: list[str] = []
    while len(codes) < count:
        code = "".join(rng.choice(CONSONANTS) for _ in range(length))
        if is_allowed(code, codes, forbidden):
            codes.append(code)
    return codes


def is_allowed(code: str, chosen: list[str], forbidden: set[str]) -> bool:
    return code not in forbidden and code[0] not in {other[0] for other in chosen}
