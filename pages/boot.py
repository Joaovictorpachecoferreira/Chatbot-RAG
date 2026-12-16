"""Inicia o chatbot dentro do navegador (Pyodide).

É o mesmo pacote Python do servidor: muda só que o banco SQLite fica em
memória e que as respostas são geradas pelo modo local, sem chave de API.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

APP = Path("/home/pyodide/app")
sys.path.insert(0, str(APP))

from chatbot_rag import __version__  # noqa: E402
from chatbot_rag.config import Settings  # noqa: E402
from chatbot_rag.pipeline import RAGPipeline  # noqa: E402

pipeline = RAGPipeline(
    Settings(
        docs_dir=APP / "base_conhecimento",
        db_path=Path(":memory:"),
        llm_provider="local",
        embeddings_provider="local",
    )
)
pipeline.sync_folder()


def health() -> str:
    return json.dumps(
        {
            "status": "ok",
            "version": __version__,
            **pipeline.store.stats(),
            "llm": pipeline.llm.name,
            "embeddings": pipeline.index.embedder.name,
        }
    )


def ask(question: str, top_k: int | None = None) -> str:
    return json.dumps(asdict(pipeline.ask(question.strip(), top_k)), ensure_ascii=False)
