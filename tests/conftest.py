from pathlib import Path

import pytest

from chatbot_rag.config import Settings
from chatbot_rag.pipeline import RAGPipeline
from chatbot_rag.storage import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "base_conhecimento"

MINI_DOCS = {
    "intervalos.md": """# Intervalos

## Terças

A terça maior tem quatro semitons. A terça menor tem três semitons.

## Trítono

O trítono tem seis semitons e soa instável. Ele aparece entre a terça e a sétima do acorde dominante.
""",
    "baixo.md": """# Baixo elétrico

## Técnicas

- **Slap:** o polegar bate na corda contra os trastes.
- **Palm mute:** a palma abafa as cordas perto da ponte.

## Afinação

O baixo de quatro cordas é afinado em Mi, Lá, Ré e Sol, uma oitava abaixo das quatro cordas graves do violão.
""",
}


@pytest.fixture()
def docs_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "base"
    folder.mkdir()
    for name, text in MINI_DOCS.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.fixture()
def settings(tmp_path: Path, docs_dir: Path) -> Settings:
    return Settings(docs_dir=docs_dir, db_path=tmp_path / "chatbot.db", llm_provider="local")


@pytest.fixture()
def pipeline(settings: Settings) -> RAGPipeline:
    p = RAGPipeline(settings)
    p.sync_folder()
    return p


@pytest.fixture(scope="session")
def full_pipeline(tmp_path_factory) -> RAGPipeline:
    """A base de música completa do projeto, num banco temporário."""
    db = tmp_path_factory.mktemp("db") / "chatbot.db"
    p = RAGPipeline(Settings(docs_dir=BASE, db_path=db, llm_provider="local"))
    p.sync_folder()
    return p


@pytest.fixture()
def store(tmp_path: Path) -> KnowledgeBase:
    return KnowledgeBase(tmp_path / "kb.db")
