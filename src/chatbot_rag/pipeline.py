"""O fluxo de RAG completo: guardar documentos, buscar trechos e gerar a resposta."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from .config import Settings
from .documents import Document, chunk_document, load_documents
from .embeddings import Embedder, OpenAIEmbedder, TfidfEmbedder, Vector
from .index import SearchResult, VectorIndex
from .lexical import coverage, deepest_heading, question_words, unit_relevance, units
from .llm import LLM, ExtractiveLLM, OpenAIChatLLM
from .storage import KnowledgeBase, sha256

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    number: int
    document: str
    section: str
    excerpt: str
    score: float
    cited: bool


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    llm: str
    embeddings: str
    elapsed_ms: int
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class SyncResult:
    found: int
    changed: int
    removed: int


class CachedEmbedder:
    """Guarda no SQLite os vetores de uma API de embeddings já calculados."""

    def __init__(self, inner: Embedder, store: KnowledgeBase) -> None:
        self.inner = inner
        self.store = store
        self.name = inner.name

    def fit(self, texts: Sequence[str]) -> None:
        self.inner.fit(texts)

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        texts = list(texts)
        cached = self.store.cached_vectors(self.name, texts)
        missing = [t for t in dict.fromkeys(texts) if sha256(t) not in cached]
        if missing:
            fresh = self.inner.embed_documents(missing)
            new = {sha256(t): v for t, v in zip(missing, fresh, strict=True)}
            self.store.store_vectors(self.name, new)  # type: ignore[arg-type]
            cached.update(new)  # type: ignore[arg-type]
        return [cached[sha256(t)] for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self.inner.embed_query(text)


def build_embedder(settings: Settings, store: KnowledgeBase) -> Embedder:
    if settings.embeddings_provider == "openai":
        assert settings.openai_api_key
        api = OpenAIEmbedder(
            settings.openai_api_key, settings.openai_embedding_model, settings.openai_base_url
        )
        return CachedEmbedder(api, store)
    return TfidfEmbedder()


def build_llm(settings: Settings, embedder: Embedder | None = None) -> LLM:
    if settings.resolved_llm_provider == "openai":
        assert settings.openai_api_key
        return OpenAIChatLLM(settings.openai_api_key, settings.openai_chat_model, settings.openai_base_url)
    weight = embedder.weight if isinstance(embedder, TfidfEmbedder) else None
    return ExtractiveLLM(term_weight=weight)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        store: KnowledgeBase | None = None,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or KnowledgeBase(settings.db_path)
        self.index = VectorIndex(embedder or build_embedder(settings, self.store))
        self.llm = llm or build_llm(settings, self.index.embedder)
        self._lock = threading.Lock()

    # ---- base de conhecimento ---------------------------------------------
    def _chunks(self, document: Document):
        return chunk_document(document, self.settings.chunk_size, self.settings.chunk_overlap)

    def sync_folder(self) -> SyncResult:
        """Grava no banco os documentos da pasta da base (só o que mudou)."""
        docs = load_documents(self.settings.docs_dir)
        with self._lock:
            changed = 0
            for doc in docs:
                if self.store.origin_of(doc.name) == "api":
                    continue  # um documento enviado pela API tem prioridade
                changed += self.store.upsert(doc, self._chunks(doc), origin="base")
            removed = self.store.delete_missing_base({d.name for d in docs})
            self._rebuild_index()
        return SyncResult(found=len(docs), changed=changed, removed=removed)

    def load(self) -> int:
        """Monta o índice de busca a partir do que está no banco."""
        with self._lock:
            self._rebuild_index()
        return len(self.index)

    def add_document(self, document: Document) -> int:
        with self._lock:
            chunks = self._chunks(document)
            self.store.upsert(document, chunks, origin="api")
            self._rebuild_index()
        return len(chunks)

    def remove_document(self, name: str) -> bool:
        with self._lock:
            removed = self.store.delete(name)
            if removed:
                self._rebuild_index()
        return removed

    def _rebuild_index(self) -> None:
        self.index.build(self.store.chunks())

    # ---- perguntas --------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        top_k = top_k or self.settings.top_k
        embedder = self.index.embedder
        local = isinstance(embedder, TfidfEmbedder)
        # modo local: busca mais candidatos e reordena com pontuação lexical
        pool = top_k * 3 if local else top_k
        results = self.index.search(question, top_k=pool, min_score=self.settings.min_score)
        if not results:
            return []
        if local:
            results = self._rerank(question, results, embedder.weight)[:top_k]
            if self.coverage(question, results) < self.settings.min_coverage:
                return []  # a base não cobre a pergunta: melhor dizer que não sabe
        return results

    @staticmethod
    def _rerank(question: str, results: list[SearchResult], weight) -> list[SearchResult]:
        words = question_words(question)

        def score(result: SearchResult) -> float:
            chunk = result.chunk
            heading = coverage(words, deepest_heading(chunk.section), weight)
            best_unit = max((unit_relevance(words, u, weight) for u in units(chunk.text)), default=0.0)
            return result.score + 0.25 * heading + 0.35 * best_unit

        rescored = [SearchResult(r.chunk, round(score(r), 4)) for r in results]
        return sorted(rescored, key=lambda r: r.score, reverse=True)

    def coverage(self, question: str, results: list[SearchResult]) -> float:
        """Quanto da pergunta (ponderado pela raridade das palavras) os trechos cobrem.

        Evita respostas para perguntas fora do assunto da base, como "quem ganhou o
        jogo ontem?", que às vezes casam com uma palavra comum. Só se aplica aos
        embeddings locais; com embeddings de API, o filtro é a similaridade mínima.
        """
        embedder = self.index.embedder
        if not isinstance(embedder, TfidfEmbedder):
            return 1.0
        text = "\n".join(r.chunk.text_for_index for r in results[:3])
        return coverage(question_words(question), text, embedder.weight)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        started = time.perf_counter()
        results = self.retrieve(question, top_k)
        generation = self.llm.generate(question, results)
        cited = {int(n) for n in _CITATION.findall(generation.text)}
        sources = [
            Source(
                number=number,
                document=result.chunk.document,
                section=result.chunk.section,
                excerpt=result.chunk.text,
                score=round(result.score, 4),
                cited=number in cited,
            )
            for number, result in enumerate(results, start=1)
        ]
        return Answer(
            question=question,
            answer=generation.text,
            sources=sources,
            llm=self.llm.name,
            embeddings=self.index.embedder.name,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
            usage=generation.usage,
        )
