import random

SEED = 42


def make_rng(*keys: object, seed: int = SEED) -> random.Random:
    return random.Random("-".join(str(key) for key in (seed, *keys)))
