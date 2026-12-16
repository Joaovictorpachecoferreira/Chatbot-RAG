import ast
import zipfile

from scripts.build_pages import MODULES, build
from tests.conftest import ROOT


def test_static_site_bundle(tmp_path):
    site = build(tmp_path / "_site")
    html = (site / "index.html").read_text(encoding="utf-8")
    assert '<script src="demo.js"></script>' in html
    with zipfile.ZipFile(site / "chatbot_rag.zip") as bundle:
        names = set(bundle.namelist())
    assert {f"chatbot_rag/{m}" for m in MODULES} <= names
    assert sum(n.startswith("base_conhecimento/") for n in names) >= 25
    assert "chatbot_rag/api.py" not in names  # o servidor não vai para o navegador


def test_browser_bundle_does_not_need_server_packages():
    """O pacote que roda no navegador não pode importar fastapi nem httpx no topo."""
    for module in MODULES:
        tree = ast.parse((ROOT / "src" / "chatbot_rag" / module).read_text(encoding="utf-8"))
        top_imports = [
            alias.name.split(".")[0]
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        ] + [
            node.module.split(".")[0]
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        assert not {"fastapi", "httpx", "uvicorn", "pydantic"} & set(top_imports), module
