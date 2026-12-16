"""Transforma texto em vetores para comparar perguntas com trechos.

* ``TfidfEmbedder``: roda local, sem chave e sem baixar modelos. Bom para corpora
  pequenos e para testar o projeto em qualquer máquina.
* ``OpenAIEmbedder``: embeddings densos da OpenAI (ou de uma API compatível),
  ativados com ``RAG_EMBEDDINGS=openai``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # httpx só é necessário com a API da OpenAI
    import httpx

from .text import tokenize

SparseVector = dict[str, float]
DenseVector = list[float]
Vector = SparseVector | DenseVector


class Embedder(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> None: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


def cosine(a: Vector, b: Vector) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) > len(b):
            a, b = b, a
        dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
        norm_a = math.sqrt(sum(w * w for w in a.values()))
        norm_b = math.sqrt(sum(w * w for w in b.values()))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError("Vetores com tamanhos diferentes")
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
    else:
        raise TypeError("Não dá para comparar vetor esparso com vetor denso")
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class TfidfEmbedder:
    """TF-IDF com tf sublinear e idf suavizado, em vetores esparsos (dict)."""

    name = "local-tfidf"

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self._default_idf = 1.0

    def fit(self, texts: Sequence[str]) -> None:
        n_docs = len(texts)
        document_frequency: Counter[str] = Counter()
        for text in texts:
            document_frequency.update(set(tokenize(text)))
        self.idf = {term: math.log((1 + n_docs) / (1 + df)) + 1.0 for term, df in document_frequency.items()}
        self._default_idf = math.log(1 + n_docs) + 1.0

    def weight(self, term: str) -> float:
        """Peso (idf) de um termo: palavras raras na base valem mais."""
        return self.idf.get(term, self._default_idf)

    def _vector(self, text: str, known_terms_only: bool) -> SparseVector:
        counts = Counter(tokenize(text))
        vector: SparseVector = {}
        for term, count in counts.items():
            if term in self.idf:
                idf = self.idf[term]
            elif known_terms_only:
                continue  # termo que não existe em nenhum trecho não ajuda a busca
            else:
                idf = self._default_idf
            vector[term] = (1.0 + math.log(count)) * idf
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._vector(text, known_terms_only=False) for text in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vector(text, known_terms_only=True)


class OpenAIEmbedder:
    """Embeddings pela API /embeddings (OpenAI ou compatível)."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        client: httpx.Client | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model = model
        self.name = f"openai:{model}"
        if client is None:
            import httpx

            client = httpx.Client(timeout=30.0)
        self._client = client
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._batch_size = batch_size

    def fit(self, texts: Sequence[str]) -> None:  # embeddings prontos não precisam de ajuste
        return None

    def _embed(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = self._client.post(
                self._url, headers=self._headers, json={"model": self.model, "input": batch}
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend([float(x) for x in item["embedding"]] for item in data)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed(texts)

    def embed_query(self, text: str) -> Vector:
        return self._embed([text])[0]
