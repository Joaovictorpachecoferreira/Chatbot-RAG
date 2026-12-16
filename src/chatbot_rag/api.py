"""API HTTP do chatbot (FastAPI)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib import resources

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .documents import Document, is_valid_document_name
from .pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, examples=["Posso pausar meu plano?"])
    top_k: int | None = Field(None, ge=1, le=10)


class SourceOut(BaseModel):
    number: int
    document: str
    section: str
    excerpt: str
    score: float
    cited: bool


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    llm: str
    embeddings: str
    elapsed_ms: int
    usage: dict[str, int]


class DocumentIn(BaseModel):
    name: str = Field(..., examples=["modos-exoticos.md"])
    content: str = Field(..., min_length=1)


class DocumentOut(BaseModel):
    name: str
    title: str
    characters: int
    chunks: int
    origin: str
    updated_at: str


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    pipeline = pipeline or RAGPipeline(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.sync_on_start and settings.docs_dir.is_dir():
            pipeline.sync_folder()
        else:
            pipeline.load()
        yield

    app = FastAPI(
        title="Chatbot RAG",
        version=__version__,
        description="Responde perguntas sobre documentos usando RAG, sempre citando as fontes.",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    def _document_out(name: str) -> DocumentOut:
        stored = next(d for d in pipeline.store.documents() if d.name == name)
        return DocumentOut(**asdict(stored))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return resources.files("chatbot_rag").joinpath("static/index.html").read_text("utf-8")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            **pipeline.store.stats(),
            "llm": pipeline.llm.name,
            "embeddings": pipeline.index.embedder.name,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        question = request.question.strip()
        if len(question) < 2:
            raise HTTPException(422, "A pergunta está vazia")
        try:
            answer = pipeline.ask(question, request.top_k)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Falha ao falar com o provedor de LLM: {exc}") from exc
        return AskResponse(**asdict(answer))

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents() -> list[DocumentOut]:
        return [DocumentOut(**asdict(d)) for d in pipeline.store.documents()]

    @app.post("/documents", response_model=DocumentOut, status_code=201)
    def add_document(document: DocumentIn) -> DocumentOut:
        """Adiciona (ou substitui) um documento no banco e reindexa."""
        if not is_valid_document_name(document.name):
            raise HTTPException(422, "Nome inválido: use letras, números, - ou _ e termine em .md ou .txt")
        content = document.content.strip()
        if not content:
            raise HTTPException(422, "O documento está vazio")
        if len(content) > settings.max_upload_chars:
            raise HTTPException(413, f"Documento maior que {settings.max_upload_chars} caracteres")
        pipeline.add_document(Document(name=document.name, text=content))
        return _document_out(document.name)

    @app.delete("/documents/{name}", status_code=204)
    def delete_document(name: str) -> None:
        if not pipeline.remove_document(name):
            raise HTTPException(404, "Documento não encontrado")

    @app.post("/reindex")
    def reindex() -> dict:
        """Relê a pasta da base e grava no banco o que mudou. Envios pela API ficam."""
        result = pipeline.sync_folder()
        return {**asdict(result), **pipeline.store.stats()}

    return app
