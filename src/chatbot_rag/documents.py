"""Leitura de documentos e divisão em trechos (chunks) para a busca."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import split_sentences

SUPPORTED_SUFFIXES = (".md", ".txt")
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SAFE_NAME = re.compile(r"^[\w\-. ]{1,100}\.(md|txt)$", re.UNICODE)


@dataclass(frozen=True)
class Document:
    name: str
    text: str

    @property
    def title(self) -> str:
        for line in self.text.splitlines():
            match = _HEADING.match(line.strip())
            if match and len(match.group(1)) == 1:
                return match.group(2)
        return Path(self.name).stem.replace("-", " ").replace("_", " ").capitalize()


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict, compare=False)

    @property
    def text_for_index(self) -> str:
        """Texto usado na busca: inclui a seção para dar contexto ao trecho."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def is_valid_document_name(name: str) -> bool:
    return bool(_SAFE_NAME.match(name)) and ".." not in name and "/" not in name


def load_documents(folder: Path) -> list[Document]:
    """Lê os arquivos .md e .txt de uma pasta (sem entrar em subpastas)."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Pasta de documentos não encontrada: {folder}")
    documents = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            if path.name.lower() == "leia-me.md":
                continue
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append(Document(name=path.name, text=text))
    return documents


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """Agrupa os parágrafos de um Markdown pelo título da seção onde estão."""
    sections: list[tuple[str, list[str]]] = []
    headings: dict[int, str] = {}
    current: list[str] = []
    paragraph: list[str] = []

    def heading_path() -> str:
        return " > ".join(headings[level] for level in sorted(headings))

    def flush_paragraph() -> None:
        if paragraph:
            current.append("\n".join(paragraph).strip())
            paragraph.clear()

    section_name = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        match = _HEADING.match(line.strip())
        if match:
            flush_paragraph()
            if current:
                sections.append((section_name, current))
                current = []
            level = len(match.group(1))
            headings = {lvl: name for lvl, name in headings.items() if lvl < level}
            headings[level] = match.group(2)
            section_name = heading_path()
        elif not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line.strip())
    flush_paragraph()
    if current:
        sections.append((section_name, current))
    return sections


def _split_long(paragraph: str, size: int) -> list[str]:
    """Quebra um parágrafo grande em pedaços de até ``size`` caracteres.

    Respeita as quebras de linha (itens de lista e linhas de tabela ficam inteiros)
    e, se uma linha sozinha passar do limite, quebra essa linha por frase.
    """
    if len(paragraph) <= size:
        return [paragraph]
    units: list[tuple[str, str]] = []  # (texto, separador usado antes dele)
    for line in paragraph.splitlines():
        if len(line) <= size:
            units.append((line, "\n"))
            continue
        for index, sentence in enumerate(split_sentences(line)):
            while len(sentence) > size:  # frase enorme: corta no limite
                units.append((sentence[:size], " "))
                sentence = sentence[size:]
            units.append((sentence, "\n" if index == 0 else " "))
    pieces: list[str] = []
    buffer = ""
    for text, separator in units:
        candidate = f"{buffer}{separator}{text}" if buffer else text
        if len(candidate) > size and buffer:
            pieces.append(buffer)
            buffer = text
        else:
            buffer = candidate
    if buffer:
        pieces.append(buffer)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Últimas linhas ou frases do trecho, somando até ``overlap`` caracteres."""
    if overlap <= 0:
        return ""
    kept: list[str] = []
    total = 0
    for sentence in reversed(split_sentences(text)):
        if total + len(sentence) > overlap:
            break
        kept.insert(0, sentence)
        total += len(sentence) + 1
    return "\n".join(kept)


def chunk_document(document: Document, size: int = 700, overlap: int = 120) -> list[Chunk]:
    """Divide um documento em trechos que respeitam as seções do Markdown.

    Um trecho nunca mistura duas seções. Dentro de uma seção, os parágrafos são
    agrupados até ``size`` caracteres, e o trecho seguinte repete as últimas frases
    do anterior (``overlap``) para não cortar uma ideia ao meio.
    """
    chunks: list[Chunk] = []
    stem = Path(document.name).stem
    for section, paragraphs in _sections(document.text):
        pieces = [piece for p in paragraphs for piece in _split_long(p, size)]
        buffer = ""
        carried = ""
        for piece in pieces:
            candidate = f"{buffer}\n\n{piece}".strip()
            if len(candidate) > size and buffer.strip() != carried.strip():
                chunks.append(_make_chunk(stem, document.name, section, buffer, len(chunks)))
                carried = _tail(buffer, overlap)
                buffer = f"{carried}\n\n{piece}".strip() if carried else piece
            else:
                buffer = candidate
        if buffer and buffer.strip() != carried.strip():
            chunks.append(_make_chunk(stem, document.name, section, buffer, len(chunks)))
    return chunks


def _make_chunk(stem: str, name: str, section: str, text: str, position: int) -> Chunk:
    return Chunk(id=f"{stem}#{position}", document=name, section=section, text=text.strip())
