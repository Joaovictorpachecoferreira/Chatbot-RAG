"""Monta a versão estática do chatbot (pasta _site) para o GitHub Pages.

    python scripts/build_pages.py

A página usa a mesma tela de chat do servidor; o arquivo pages/demo.js troca
as chamadas à API por chamadas ao pacote Python rodando no navegador.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "chatbot_rag"
# Só o necessário para buscar e responder; API, CLI e servidor ficam de fora.
MODULES = [
    "__init__.py",
    "config.py",
    "documents.py",
    "embeddings.py",
    "index.py",
    "lexical.py",
    "llm.py",
    "pipeline.py",
    "prompts.py",
    "storage.py",
    "text.py",
]


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    with zipfile.ZipFile(out / "chatbot_rag.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in MODULES:
            bundle.write(PACKAGE / name, f"chatbot_rag/{name}")
        for doc in sorted((ROOT / "base_conhecimento").glob("*.md")):
            bundle.write(doc, f"base_conhecimento/{doc.name}")

    shutil.copy(ROOT / "pages" / "boot.py", out / "boot.py")
    shutil.copy(ROOT / "pages" / "demo.js", out / "demo.js")

    html = (PACKAGE / "static" / "index.html").read_text(encoding="utf-8")
    marker = "<script>\nconst chat"
    if marker not in html:
        raise SystemExit("não achei o script da tela de chat em static/index.html")
    html = html.replace(marker, '<script src="demo.js"></script>\n' + marker, 1)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out


if __name__ == "__main__":
    target = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site")
    print(f"Site gerado em {target}")
