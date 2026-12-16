import pytest
from fastapi.testclient import TestClient

from chatbot_rag.api import create_app


@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Chatbot de Música" in response.text


def test_health(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["documents"] == 2
    assert data["llm"] == "local-extrativo"


def test_ask(client):
    response = client.post("/ask", json={"question": "Como é a afinação do baixo de quatro cordas?"})
    assert response.status_code == 200
    data = response.json()
    assert "Mi, Lá, Ré e Sol" in data["answer"]
    assert data["sources"][0]["document"] == "baixo.md"


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "Teste?", "top_k": 50}).status_code == 422


def test_document_lifecycle(client):
    content = "# Modos exóticos\n\nA escala húngara menor tem duas segundas aumentadas."
    created = client.post("/documents", json={"name": "exoticos.md", "content": content})
    assert created.status_code == 201
    assert created.json()["origin"] == "api"
    answer = client.post("/ask", json={"question": "Quantas segundas aumentadas tem a escala húngara menor?"})
    assert answer.json()["sources"][0]["document"] == "exoticos.md"
    assert client.delete("/documents/exoticos.md").status_code == 204
    assert client.delete("/documents/exoticos.md").status_code == 404


def test_document_validation(client):
    assert client.post("/documents", json={"name": "../x.md", "content": "oi"}).status_code == 422
    assert client.post("/documents", json={"name": "x.md", "content": "   "}).status_code == 422


def test_reindex(client):
    data = client.post("/reindex").json()
    assert data["found"] == 2
    assert data["documents"] == 2
