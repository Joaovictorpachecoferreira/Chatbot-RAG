"""Banco de dados próprio do chatbot (SQLite).

Guarda os documentos da base de conhecimento, os trechos gerados a partir deles e,
quando se usa embeddings de uma API, um cache dos vetores para não pagar duas
vezes pelo mesmo texto. É um arquivo só, fácil de copiar, inspecionar com
qualquer cliente SQL e montar como volume no Docker.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .documents import Chunk, Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    name        TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL,
    content_sha TEXT NOT NULL,
    origin      TEXT NOT NULL CHECK (origin IN ('base', 'api')),
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id        TEXT PRIMARY KEY,
    document  TEXT NOT NULL REFERENCES documents(name) ON DELETE CASCADE,
    position  INTEGER NOT NULL,
    section   TEXT NOT NULL,
    text      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document, position);
CREATE TABLE IF NOT EXISTS embedding_cache (
    model    TEXT NOT NULL,
    text_sha TEXT NOT NULL,
    vector   TEXT NOT NULL,
    PRIMARY KEY (model, text_sha)
);
"""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StoredDocument:
    name: str
    title: str
    characters: int
    chunks: int
    origin: str
    updated_at: str


class KnowledgeBase:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # ---- documentos -------------------------------------------------------
    def upsert(self, document: Document, chunks: Iterable[Chunk], origin: str) -> bool:
        """Grava o documento e seus trechos. Devolve False se nada mudou."""
        digest = sha256(document.text)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT content_sha, origin FROM documents WHERE name = ?", (document.name,)
            ).fetchone()
            if row and row["content_sha"] == digest and row["origin"] == origin:
                return False
            self._conn.execute("DELETE FROM documents WHERE name = ?", (document.name,))
            self._conn.execute(
                "INSERT INTO documents (name, title, content, content_sha, origin, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (document.name, document.title, document.text, digest, origin, now),
            )
            self._conn.executemany(
                "INSERT INTO chunks (id, document, position, section, text) VALUES (?, ?, ?, ?, ?)",
                [(c.id, document.name, position, c.section, c.text) for position, c in enumerate(chunks)],
            )
        return True

    def delete(self, name: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM documents WHERE name = ?", (name,))
        return cursor.rowcount > 0

    def delete_missing_base(self, keep: set[str]) -> int:
        """Remove documentos da base que sumiram da pasta (os enviados pela API ficam)."""
        with self._lock, self._conn:
            names = [
                r["name"] for r in self._conn.execute("SELECT name FROM documents WHERE origin = 'base'")
            ]
            removed = [n for n in names if n not in keep]
            self._conn.executemany("DELETE FROM documents WHERE name = ?", [(n,) for n in removed])
        return len(removed)

    def origin_of(self, name: str) -> str | None:
        row = self._conn.execute("SELECT origin FROM documents WHERE name = ?", (name,)).fetchone()
        return row["origin"] if row else None

    def documents(self) -> list[StoredDocument]:
        rows = self._conn.execute(
            """
            SELECT d.name, d.title, length(d.content) AS characters, d.origin, d.updated_at,
                   (SELECT count(*) FROM chunks c WHERE c.document = d.name) AS chunks
            FROM documents d ORDER BY d.name
            """
        ).fetchall()
        return [StoredDocument(**dict(row)) for row in rows]

    def chunks(self) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT id, document, section, text FROM chunks ORDER BY document, position"
        ).fetchall()
        return [Chunk(id=r["id"], document=r["document"], section=r["section"], text=r["text"]) for r in rows]

    def stats(self) -> dict[str, int]:
        row = self._conn.execute(
            """
            SELECT (SELECT count(*) FROM documents) AS documents,
                   (SELECT count(*) FROM chunks) AS chunks,
                   (SELECT coalesce(sum(length(content)), 0) FROM documents) AS characters
            """
        ).fetchone()
        return dict(row)

    # ---- cache de embeddings ----------------------------------------------
    def cached_vectors(self, model: str, texts: list[str]) -> dict[str, list[float]]:
        digests = [sha256(t) for t in texts]
        found: dict[str, list[float]] = {}
        for start in range(0, len(digests), 500):
            part = digests[start : start + 500]
            marks = ",".join("?" * len(part))
            rows = self._conn.execute(
                f"SELECT text_sha, vector FROM embedding_cache WHERE model = ? AND text_sha IN ({marks})",
                (model, *part),
            )
            found.update({r["text_sha"]: json.loads(r["vector"]) for r in rows})
        return found

    def store_vectors(self, model: str, items: dict[str, list[float]]) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (model, text_sha, vector) VALUES (?, ?, ?)",
                [(model, sha, json.dumps(vec)) for sha, vec in items.items()],
            )
