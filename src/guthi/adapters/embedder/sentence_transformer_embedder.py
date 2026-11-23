"""SentenceTransformerEmbedder: all-MiniLM-L6-v2 on CPU, run off the event loop."""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast


class _TextEncoder(Protocol):
    """The part of a SentenceTransformer model this adapter uses."""

    def encode(self, sentences: list[str], normalize_embeddings: bool) -> Sequence[Any]: ...


class SentenceTransformerEmbedder:
    """Loads the model on first use (needs the embed extra) and encodes in a thread."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        load_encoder: Callable[[], _TextEncoder] | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._load_encoder = load_encoder or self._load_sentence_transformer
        self._encoder: _TextEncoder | None = None
        self._lock = asyncio.Lock()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one normalised vector per text."""
        if not texts:
            return []
        encoder = await self._get_encoder()
        vectors = await asyncio.to_thread(encoder.encode, texts, normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in vectors]

    async def _get_encoder(self) -> _TextEncoder:
        """Load the model once, in a thread, even if several calls arrive together."""
        async with self._lock:
            if self._encoder is None:
                self._encoder = await asyncio.to_thread(self._load_encoder)
            return self._encoder

    def _load_sentence_transformer(self) -> _TextEncoder:
        """Import and load sentence-transformers (imported here: it is an optional extra)."""
        from sentence_transformers import SentenceTransformer

        # The library's own encode() signature is wider than the part this adapter uses.
        return cast(_TextEncoder, SentenceTransformer(self._model_name, device=self._device))
