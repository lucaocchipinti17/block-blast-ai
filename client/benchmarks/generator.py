import hashlib
import random

from client.core.pieces import ALL_PIECES
from client.core.types import snapshot

CATALOG = tuple((name, snapshot(piece, 5)) for name, piece in sorted(ALL_PIECES.items()))
FINGERPRINT = hashlib.sha256(repr(CATALOG).encode()).hexdigest()


def banks(seed: int):
    rng = random.Random(seed)
    while True:
        yield tuple(piece for _, piece in rng.choices(CATALOG, k=3))
