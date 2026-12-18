import random

SEED = 42


def make_rng(*keys: object) -> random.Random:
    return random.Random("-".join(str(key) for key in (SEED, *keys)))
