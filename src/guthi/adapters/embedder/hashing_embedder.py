"""HashingEmbedder: bag-of-words vectors with stable hashing; no model, no torch.

Much weaker than MiniLM; used where the embed extra is not installed (CI, quick emulation).
"""

import hashlib
import re

import numpy as np

_WORD_PATTERN = re.compile(r"[a-z]+|\d+")


class HashingEmbedder:
    """Each word adds 1 to one of `dimensions` slots; vectors are L2-normalised."""

    def __init__(self, dimensions: int = 512) -> None:
        self._dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one normalised vector per text."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = np.zeros(self._dimensions)
        for word in _WORD_PATTERN.findall(text.lower()):
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self._dimensions] += 1.0
        norm = float(np.linalg.norm(vector))
        return [float(value) for value in (vector / norm if norm else vector)]
