"""Ponto de entrada do uvicorn: ``uvicorn chatbot_rag.main:app``."""

from .api import create_app

app = create_app()
