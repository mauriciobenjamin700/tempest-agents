"""Vector stores — persist chunk embeddings and retrieve by similarity.

The missing half of RAG over your own knowledge: index chunks once, then
answer questions cheaply by nearest-neighbor search instead of re-embedding
everything each request. :class:`VectorStore` is a Protocol so the store is
swappable; this package ships an in-memory one (dev/tests) and
:class:`~tempest_agents.genai.rag.ChromaVectorStore`. A store over your own
database (``tempest-fastapi-sdk`` ships ``PgVectorStore`` on pgvector; the
Django recipe in the docs writes one on the Django ORM) implements the same
Protocol.

Every store shares one indexing contract: ``add`` **replaces** every chunk
previously stored for the sources named in the batch (so re-indexing an edited
document never leaves its old version, or a stale tail of it, behind), and
chunks are identified by ``(source, index, text)`` — never by
``(source, index)`` alone, which :func:`chunk_text` repeats on every call.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from tempest_agents.genai.embeddings import cosine_similarity
from tempest_agents.genai.rag.schemas import Chunk, _unique_batch


@runtime_checkable
class VectorStore(Protocol):
    """Persist chunk vectors and search them by similarity."""

    async def add(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        """Store ``chunks`` with their aligned ``vectors``.

        The package's stores replace every chunk previously stored for the
        sources in ``chunks``; a custom store should do the same, or
        re-indexing a source leaves its old chunks searchable.

        Args:
            chunks (Sequence[Chunk]): The chunks to index.
            vectors (Sequence[list[float]]): One embedding per chunk, in the
                same order.
        """
        ...

    async def search(self, vector: list[float], *, top_k: int = 5) -> list[Chunk]:
        """Return the ``top_k`` chunks most similar to ``vector``."""
        ...


class InMemoryVectorStore:
    """A dict-backed vector store — dev, tests, small corpora.

    Cosine similarity over every stored vector (linear scan). Fine up to a
    few thousand chunks; use a database-backed store (the SDK's
    ``PgVectorStore``, :class:`~tempest_agents.genai.rag.ChromaVectorStore`,
    or your own) beyond that.
    """

    def __init__(self) -> None:
        """Initialize an empty store."""
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    async def add(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        """Store ``chunks``, replacing what their sources held before.

        Every chunk already stored for a source named in ``chunks`` is
        dropped first; identical chunks in the batch are kept once.

        Args:
            chunks (Sequence[Chunk]): The chunks to store — every chunk of a
                source in one call.
            vectors (Sequence[list[float]]): One vector per chunk, aligned.

        Raises:
            ValueError: When the counts differ.
        """
        pairs = _unique_batch(chunks, vectors)
        sources = {chunk.source for chunk in chunks}
        kept = [
            (chunk, vector)
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
            if chunk.source not in sources
        ]
        kept.extend(pairs)
        self._chunks = [chunk for chunk, _ in kept]
        self._vectors = [vector for _, vector in kept]

    async def search(self, vector: list[float], *, top_k: int = 5) -> list[Chunk]:
        """Return the ``top_k`` most similar chunks (with ``score`` set).

        Args:
            vector (list[float]): The query vector.
            top_k (int): How many chunks to return.

        Returns:
            list[Chunk]: Chunks ordered by descending cosine similarity,
            each with its ``score`` populated. Empty when ``top_k <= 0`` -
            the same contract as ``ChromaVectorStore.search``. A negative
            ``top_k`` used to reach the slice as ``scored[:-3]`` and return
            every chunk but the last three.
        """
        if top_k <= 0:
            return []
        scored = [
            chunk.model_copy(update={"score": cosine_similarity(vector, stored)})
            for chunk, stored in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda c: c.score or 0.0, reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        """Return how many chunks are stored."""
        return len(self._chunks)


__all__: list[str] = [
    "InMemoryVectorStore",
    "VectorStore",
]
