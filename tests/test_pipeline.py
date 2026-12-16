from chatbot_rag.documents import Document
from chatbot_rag.pipeline import RAGPipeline
from chatbot_rag.prompts import NOT_FOUND


def test_answers_with_cited_source(pipeline):
    answer = pipeline.ask("Quantos semitons tem o trítono?")
    assert "seis semitons" in answer.answer
    assert answer.sources[0].document == "intervalos.md"
    assert answer.sources[0].cited
    assert answer.llm == "local-extrativo"


def test_refuses_question_outside_the_base(pipeline):
    answer = pipeline.ask("Qual a capital da Austrália?")
    assert answer.answer == NOT_FOUND
    assert answer.sources == []


def test_sync_is_incremental_and_removes_deleted_files(pipeline, docs_dir):
    again = pipeline.sync_folder()
    assert again.found == 2 and again.changed == 0 and again.removed == 0
    (docs_dir / "baixo.md").unlink()
    result = pipeline.sync_folder()
    assert result.removed == 1
    assert {d.name for d in pipeline.store.documents()} == {"intervalos.md"}


def test_api_document_wins_over_folder(pipeline, docs_dir):
    pipeline.add_document(Document("baixo.md", "# Baixo\n\nO baixo de cinco cordas ganha um Si grave."))
    pipeline.sync_folder()
    assert pipeline.store.origin_of("baixo.md") == "api"
    assert "cinco cordas" in pipeline.ask("Qual a corda extra do baixo de cinco cordas?").answer


def test_database_survives_restart(settings, pipeline):
    fresh = RAGPipeline(settings)
    assert fresh.load() == len(pipeline.index)
    assert "seis semitons" in fresh.ask("Quantos semitons tem o trítono?").answer


def test_remove_document(pipeline):
    assert pipeline.remove_document("baixo.md") is True
    assert pipeline.remove_document("baixo.md") is False


def test_full_music_base(full_pipeline):
    stats = full_pipeline.store.stats()
    assert stats["documents"] >= 25
    assert stats["characters"] > 100_000
    answer = full_pipeline.ask("O que é o modo frígio?")
    assert answer.sources[0].document == "modos-gregos.md"
    assert "♭2" in answer.answer
