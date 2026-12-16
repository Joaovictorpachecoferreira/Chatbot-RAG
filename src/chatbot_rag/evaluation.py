"""Avaliação da busca: o trecho certo aparece entre os primeiros resultados?

Métricas clássicas de recuperação de informação:
* hit@1 e hit@k: em quantas perguntas o documento esperado veio em 1º / no top-k;
* MRR (mean reciprocal rank): média de 1/posição do primeiro acerto.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import RAGPipeline


@dataclass(frozen=True)
class Question:
    question: str
    expected_document: str


@dataclass
class Report:
    top_k: int
    total: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    misses: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "top_k": self.top_k,
            "total": self.total,
            "hit@1": round(self.hit_at_1, 3),
            f"hit@{self.top_k}": round(self.hit_at_k, 3),
            "mrr": round(self.mrr, 3),
            "misses": self.misses,
        }

    def summary(self) -> str:
        lines = [
            f"Perguntas avaliadas: {self.total}",
            f"  hit@1   {self.hit_at_1:.0%}",
            f"  hit@{self.top_k}   {self.hit_at_k:.0%}",
            f"  MRR     {self.mrr:.2f}",
        ]
        for miss in self.misses:
            lines.append(f"  errou: {miss['question']!r} (esperado {miss['expected']}, veio {miss['got']})")
        return "\n".join(lines)


def load_questions(path: Path) -> list[Question]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Question(item["pergunta"], item["documento_esperado"]) for item in data]


def evaluate(pipeline: RAGPipeline, questions: list[Question], top_k: int = 3) -> Report:
    if not questions:
        raise ValueError("Nenhuma pergunta para avaliar")
    hits_1 = hits_k = 0
    reciprocal = 0.0
    misses = []
    for item in questions:
        documents = [r.chunk.document for r in pipeline.retrieve(item.question, top_k=top_k)]
        if documents and documents[0] == item.expected_document:
            hits_1 += 1
        if item.expected_document in documents:
            hits_k += 1
            reciprocal += 1 / (documents.index(item.expected_document) + 1)
        else:
            misses.append(
                {
                    "question": item.question,
                    "expected": item.expected_document,
                    "got": documents[:1],
                }
            )
    n = len(questions)
    return Report(top_k, n, hits_1 / n, hits_k / n, reciprocal / n, misses)
