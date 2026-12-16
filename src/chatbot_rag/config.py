"""Configuração lida de variáveis de ambiente.

Nenhuma chave fica no código: a chave da OpenAI (ou de um serviço compatível)
entra só por ``OPENAI_API_KEY``. Sem chave, tudo funciona em modo local.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCS_DIR = Path("base_conhecimento")
DEFAULT_DB_PATH = Path("dados") / "chatbot.db"


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} precisa ser um número inteiro, recebi {value!r}") from exc


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} precisa ser um número, recebi {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = DEFAULT_DOCS_DIR
    db_path: Path | str = DEFAULT_DB_PATH
    llm_provider: str = "auto"  # auto | local | openai
    embeddings_provider: str = "local"  # local | openai
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 4
    min_score: float = 0.08
    min_coverage: float = 0.5
    max_upload_chars: int = 200_000
    sync_on_start: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        docs_dir = os.getenv("RAG_DOCS_DIR")
        settings = cls(
            docs_dir=Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR,
            db_path=os.getenv("RAG_DB_PATH") or DEFAULT_DB_PATH,
            llm_provider=os.getenv("RAG_LLM_PROVIDER", "auto").strip().lower(),
            embeddings_provider=os.getenv("RAG_EMBEDDINGS", "local").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            chunk_size=_int("RAG_CHUNK_SIZE", 700),
            chunk_overlap=_int("RAG_CHUNK_OVERLAP", 120),
            top_k=_int("RAG_TOP_K", 4),
            min_score=_float("RAG_MIN_SCORE", 0.08),
            min_coverage=_float("RAG_MIN_COVERAGE", 0.5),
            sync_on_start=os.getenv("RAG_SYNC_ON_START", "1").strip().lower()
            not in {"0", "false", "nao", "não"},
        )
        settings.validate()
        return settings

    @property
    def resolved_llm_provider(self) -> str:
        if self.llm_provider == "auto":
            return "openai" if self.openai_api_key else "local"
        return self.llm_provider

    def validate(self) -> None:
        if self.llm_provider not in {"auto", "local", "openai"}:
            raise ValueError("RAG_LLM_PROVIDER deve ser auto, local ou openai")
        if self.embeddings_provider not in {"local", "openai"}:
            raise ValueError("RAG_EMBEDDINGS deve ser local ou openai")
        needs_key = self.resolved_llm_provider == "openai" or self.embeddings_provider == "openai"
        if needs_key and not self.openai_api_key:
            raise ValueError("Defina OPENAI_API_KEY para usar a OpenAI, ou use o modo local")
        if self.chunk_size < 100:
            raise ValueError("RAG_CHUNK_SIZE deve ser pelo menos 100")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP deve ficar entre 0 e RAG_CHUNK_SIZE")
        if self.top_k < 1:
            raise ValueError("RAG_TOP_K deve ser pelo menos 1")
