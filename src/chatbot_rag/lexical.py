"""Pontuação lexical de frases e trechos, usada no modo local.

Serve para duas coisas:
* reordenar os trechos trazidos pela busca vetorial (busca em dois estágios:
  primeiro pega candidatos por similaridade, depois reordena com mais cuidado);
* escolher as frases que entram na resposta extrativa.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .text import content_words, split_sentences, tables_to_sentences, tokenize, word_matches

TermWeight = Callable[[str], float]
_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
_LABEL = re.compile(r"^\s*(?:[-*+]|\d+[.)])?\s*\**([^:*\n]{1,60}?)\**\s*:\s*\S")


def uniform_weight(term: str) -> float:
    return 1.0


def question_words(question: str) -> list[str]:
    return list(dict.fromkeys(content_words(question)))


def coverage(words: list[str], text: str, weight: TermWeight = uniform_weight) -> float:
    """Fração da pergunta (ponderada) cujas palavras aparecem no texto."""
    if not words:
        return 0.0
    terms = set(tokenize(text))
    total = sum(weight(w) for w in words) or 1.0
    return sum(weight(w) for w in words if word_matches(w, terms)) / total


def units(text: str) -> list[str]:
    """Divide um trecho em unidades de resposta.

    Itens de lista e linhas de tabela ficam inteiros (cada um é um fato completo);
    parágrafos comuns são divididos em frases.
    """
    result: list[str] = []
    for line in tables_to_sentences(text).splitlines():
        line = line.strip()
        if not line:
            continue
        if _LIST_ITEM.match(line) and len(line) <= 400:
            result.append(line)
        else:
            result.extend(split_sentences(line))
    return result


def unit_relevance(words: list[str], unit: str, weight: TermWeight = uniform_weight) -> float:
    """Nota de uma frase: pesos das palavras da pergunta que ela contém,
    divididos por uma potência do tamanho (frases curtas e diretas ganham)."""
    terms = set(tokenize(unit))
    if not terms or not words:
        return 0.0
    total = sum(weight(w) for w in words) or 1.0
    matched = 0.0
    for word in words:
        if word in terms:
            matched += weight(word)
        elif word_matches(word, terms):
            matched += 0.6 * weight(word)
    score = (matched / total) * 3.0 / len(terms) ** 0.35
    if unit.rstrip().endswith(":"):
        score *= 0.5  # frase que só introduz uma lista
    elif _defines(words, unit, weight):
        score *= 1.8  # item no formato "Termo: explicação" sobre o termo perguntado
    return score


def _defines(words: list[str], unit: str, weight: TermWeight) -> bool:
    """True quando a frase define o termo principal da pergunta ("Slap: ...").

    O termo principal é a palavra mais rara da pergunta; assim "O que é o modo
    frígio?" não premia a definição genérica de "Modo".
    """
    match = _LABEL.match(unit)
    if not match or not words:
        return False
    key = max(words, key=weight)
    return key in content_words(match.group(1))


def deepest_heading(section: str) -> str:
    """Títulos da seção sem o título do documento ("Modos menores > Frígio")."""
    parts = section.split(" > ") if section else []
    return " ".join(parts[1:]) if len(parts) > 1 else "".join(parts)
