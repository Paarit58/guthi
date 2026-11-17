"""Tests for SentenceTransformerEmbedder with a fake encoder, plus a real-model check."""

import pytest

from guthi.adapters.embedder.sentence_transformer_embedder import SentenceTransformerEmbedder


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], bool]] = []

    def encode(self, sentences: list[str], normalize_embeddings: bool) -> list[list[float]]:
        self.calls.append((sentences, normalize_embeddings))
        return [[float(len(sentence)), 0.0] for sentence in sentences]


async def test_embeds_texts_in_order_and_loads_model_once() -> None:
    encoder = FakeEncoder()
    loads: list[int] = []

    def load() -> FakeEncoder:
        loads.append(1)
        return encoder

    embedder = SentenceTransformerEmbedder(load_encoder=load)

    assert await embedder.embed(["ab", "abcd"]) == [[2.0, 0.0], [4.0, 0.0]]
    assert await embedder.embed(["x"]) == [[1.0, 0.0]]
    assert loads == [1]
    assert encoder.calls[0] == (["ab", "abcd"], True)


async def test_returns_nothing_for_no_texts() -> None:
    assert await SentenceTransformerEmbedder(load_encoder=FakeEncoder).embed([]) == []


async def test_embeds_with_the_real_minilm_model() -> None:
    pytest.importorskip("sentence_transformers")
    embedder = SentenceTransformerEmbedder()

    vectors = await embedder.embed(["What is 2 + 2?", "Symptoms of dengue"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 384
