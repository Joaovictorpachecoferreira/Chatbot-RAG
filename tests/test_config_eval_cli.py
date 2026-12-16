import json

import pytest

from chatbot_rag import cli
from chatbot_rag.config import Settings
from chatbot_rag.evaluation import Question, evaluate, load_questions

ROOT_QUESTIONS = "avaliacao/perguntas.json"


def test_auto_provider_depends_on_key():
    assert Settings(openai_api_key=None).resolved_llm_provider == "local"
    assert Settings(openai_api_key="k").resolved_llm_provider == "openai"


def test_openai_without_key_is_rejected():
    with pytest.raises(ValueError):
        Settings(llm_provider="openai", openai_api_key=None).validate()


def test_from_env(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("RAG_LLM_PROVIDER", "local")
    settings = Settings.from_env()
    assert settings.top_k == 7
    assert settings.resolved_llm_provider == "local"


def test_evaluate_small_set(pipeline):
    report = evaluate(
        pipeline,
        [
            Question("Quantos semitons tem a terça maior?", "intervalos.md"),
            Question("O que é slap?", "baixo.md"),
        ],
        top_k=2,
    )
    assert report.total == 2
    assert report.hit_at_k == 1.0


def test_full_evaluation_meets_quality_bar(full_pipeline):
    from tests.conftest import ROOT

    questions = load_questions(ROOT / ROOT_QUESTIONS)
    report = evaluate(full_pipeline, questions, top_k=3)
    assert report.total >= 60
    assert report.hit_at_k >= 0.9
    assert report.mrr >= 0.8


def test_cli_ask(monkeypatch, settings, capsys):
    monkeypatch.setenv("RAG_DOCS_DIR", str(settings.docs_dir))
    monkeypatch.setenv("RAG_DB_PATH", str(settings.db_path))
    monkeypatch.setenv("RAG_LLM_PROVIDER", "local")
    cli.main(["perguntar", "Quantos semitons tem o trítono?"])
    out = capsys.readouterr().out
    assert "seis semitons" in out


def test_cli_evaluate_json(monkeypatch, settings, tmp_path, capsys):
    questions = tmp_path / "q.json"
    questions.write_text(
        json.dumps([{"pergunta": "O que é slap?", "documento_esperado": "baixo.md"}]), encoding="utf-8"
    )
    monkeypatch.setenv("RAG_DOCS_DIR", str(settings.docs_dir))
    monkeypatch.setenv("RAG_DB_PATH", str(settings.db_path))
    cli.main(["avaliar", "--questions", str(questions), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["hit@3"] == 1.0
