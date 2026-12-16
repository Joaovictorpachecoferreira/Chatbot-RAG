import pytest

from chatbot_rag.documents import Document, chunk_document, is_valid_document_name, load_documents


def test_load_documents(docs_dir):
    docs = load_documents(docs_dir)
    assert {d.name for d in docs} == {"intervalos.md", "baixo.md"}
    assert next(d for d in docs if d.name == "baixo.md").title == "Baixo elétrico"


def test_load_documents_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nao-existe")


def test_chunks_keep_sections_apart(docs_dir):
    doc = next(d for d in load_documents(docs_dir) if d.name == "intervalos.md")
    chunks = chunk_document(doc, size=700, overlap=100)
    sections = [c.section for c in chunks]
    assert "Intervalos > Terças" in sections
    assert "Intervalos > Trítono" in sections
    assert all(c.id.startswith("intervalos#") for c in chunks)


def test_long_section_is_split_with_overlap():
    text = "# Doc\n\n## Parte\n\n" + "\n".join(f"- Item número {i} com algum texto." for i in range(60))
    chunks = chunk_document(Document("longo.md", text), size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 for c in chunks)
    # cada item de lista fica inteiro
    assert all("Item número" in line for c in chunks for line in c.text.splitlines() if line.strip())


@pytest.mark.parametrize(
    ("name", "ok"),
    [("modos.md", True), ("notas_2.txt", True), ("../x.md", False), ("a/b.md", False), ("x.pdf", False)],
)
def test_document_names(name, ok):
    assert is_valid_document_name(name) is ok
