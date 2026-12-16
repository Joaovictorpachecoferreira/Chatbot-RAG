"""Índice vetorial em memória: guarda os trechos e devolve os mais parecidos."""

from __future__ import annotations

from dataclasses import dataclass

from .documents import Chunk
from .embeddings import Embedder, Vector, cosine


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorIndex:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._vectors: list[Vector] = []

    def build(self, chunks: list[Chunk]) -> None:
        texts = [chunk.text_for_index for chunk in chunks]
        self.embedder.fit(texts)
        self._vectors = self.embedder.embed_documents(texts) if texts else []
        self.chunks = list(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.0) -> list[SearchResult]:
        if not self.chunks or not query.strip():
            return []
        query_vector = self.embedder.embed_query(query)
        scored = [
            SearchResult(chunk=chunk, score=cosine(query_vector, vector))
            for chunk, vector in zip(self.chunks, self._vectors, strict=True)
        ]
        scored = [result for result in scored if result.score >= min_score]
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]
