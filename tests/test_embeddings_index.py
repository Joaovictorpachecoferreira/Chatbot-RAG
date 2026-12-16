import pytest

from chatbot_rag.documents import Chunk
from chatbot_rag.embeddings import TfidfEmbedder, cosine
from chatbot_rag.index import VectorIndex


def test_cosine_sparse_and_dense():
    assert cosine({"a": 1.0}, {"a": 2.0}) == pytest.approx(1.0)
    assert cosine({"a": 1.0}, {"b": 1.0}) == 0.0
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    with pytest.raises(TypeError):
        cosine({"a": 1.0}, [1.0])


def _chunk(i, text):
    return Chunk(id=f"d#{i}", document="d.md", section="Doc", text=text, metadata={})


def test_index_ranks_relevant_chunk_first():
    index = VectorIndex(TfidfEmbedder())
    index.build(
        [
            _chunk(0, "O modo dórico tem a sexta maior."),
            _chunk(1, "A colcheia vale meio tempo no compasso quatro por quatro."),
            _chunk(2, "O baixo elétrico tem quatro cordas."),
        ]
    )
    assert len(index) == 3
    results = index.search("quanto vale a colcheia", top_k=2, min_score=0.0)
    assert results[0].chunk.id == "d#1"


def test_rare_terms_weigh_more():
    emb = TfidfEmbedder()
    emb.fit(["acorde maior", "acorde menor", "acorde diminuto"])
    assert emb.weight("diminuto") > emb.weight("acorde")
