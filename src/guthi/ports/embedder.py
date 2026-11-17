"""Embedder: turns texts into vectors for matching questions to expert types."""

from typing import Protocol


class Embedder(Protocol):
    """Same model for questions and expert examples, so vectors are comparable."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in order."""
        ...
