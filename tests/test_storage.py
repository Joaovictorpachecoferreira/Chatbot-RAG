from chatbot_rag.documents import Document, chunk_document


def _doc(name="a.md", text="# A\n\nTexto sobre acordes."):
    doc = Document(name, text)
    return doc, chunk_document(doc, 700, 100)


def test_upsert_only_when_changed(store):
    doc, chunks = _doc()
    assert store.upsert(doc, chunks, origin="base") is True
    assert store.upsert(doc, chunks, origin="base") is False
    assert store.stats()["documents"] == 1
    assert store.origin_of("a.md") == "base"


def test_delete_cascades_chunks(store):
    doc, chunks = _doc()
    store.upsert(doc, chunks, origin="api")
    assert store.stats()["chunks"] == len(chunks)
    assert store.delete("a.md") is True
    assert store.stats() == {"documents": 0, "chunks": 0, "characters": 0}
    assert store.delete("a.md") is False


def test_delete_missing_base_keeps_api_documents(store):
    for name, origin in [("a.md", "base"), ("b.md", "base"), ("c.md", "api")]:
        doc, chunks = _doc(name)
        store.upsert(doc, chunks, origin=origin)
    removed = store.delete_missing_base({"a.md"})
    assert removed == 1
    assert {d.name for d in store.documents()} == {"a.md", "c.md"}


def test_embedding_cache(store):
    store.store_vectors("modelo", {"abc": [0.1, 0.2]})
    assert store.cached_vectors("modelo", []) == {}
