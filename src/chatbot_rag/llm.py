"""Geração da resposta a partir dos trechos encontrados.

* ``ExtractiveLLM``: modo local, sem chave. Não "inventa" texto: escolhe as frases
  dos trechos que mais combinam com a pergunta e cita de onde vieram. Serve para
  testar o fluxo inteiro de RAG sem custo.
* ``OpenAIChatLLM``: chama /chat/completions (OpenAI ou API compatível, como
  Azure OpenAI, Groq ou Ollama) e devolve também o consumo de tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # httpx só é necessário com a API da OpenAI
    import httpx

from .index import SearchResult
from .lexical import (
    TermWeight,
    coverage,
    deepest_heading,
    question_words,
    uniform_weight,
    unit_relevance,
    units,
)
from .prompts import NOT_FOUND, build_messages

_LIST_MARKER = re.compile(r"^(\s*[-*+]\s+|\s*\d+[.)]\s+)")
_MARKDOWN_EMPHASIS = re.compile(r"(\*\*|__|`)")


@dataclass
class Generation:
    text: str
    usage: dict[str, int] = field(default_factory=dict)


class LLM(Protocol):
    name: str

    def generate(self, question: str, results: list[SearchResult]) -> Generation: ...


def _clean(sentence: str) -> str:
    sentence = _LIST_MARKER.sub("", sentence)
    sentence = _MARKDOWN_EMPHASIS.sub("", sentence)
    sentence = sentence.strip()
    if sentence and sentence[-1] not in ".!?:":
        sentence += "."
    return sentence


class ExtractiveLLM:
    """Resposta extrativa: as frases mais relevantes dos trechos, com citação.

    Dois caminhos:
    * se o título da seção do melhor trecho já cobre a pergunta ("O que é o modo
      frígio?" e a seção "Frígio"), a resposta é o começo dessa seção;
    * senão, cada frase dos primeiros trechos recebe uma nota (veja ``lexical``) e
      as melhores entram na resposta, na ordem em que aparecem no texto.
    """

    name = "local-extrativo"

    def __init__(
        self,
        max_sentences: int = 3,
        max_chunks: int = 3,
        term_weight: TermWeight | None = None,
        heading_threshold: float = 0.6,
    ) -> None:
        self.max_sentences = max_sentences
        self.max_chunks = max_chunks
        self.term_weight = term_weight or uniform_weight
        self.heading_threshold = heading_threshold

    def generate(self, question: str, results: list[SearchResult]) -> Generation:
        if not results:
            return Generation(NOT_FOUND)
        words = question_words(question)

        top = results[0].chunk
        heading = deepest_heading(top.section)
        if heading and coverage(words, heading, self.term_weight) >= self.heading_threshold:
            lead = units(top.text)[: self.max_sentences]
            if lead:
                return Generation(" ".join(_clean(u) for u in lead) + " [1]")

        candidates: list[tuple[float, int, int, str]] = []
        for rank, result in enumerate(results[: self.max_chunks]):
            for position, unit in enumerate(units(result.chunk.text)):
                relevance = unit_relevance(words, unit, self.term_weight)
                if relevance <= 0 or unit.rstrip().endswith(":"):
                    continue
                score = relevance + 0.5 * result.score - 0.1 * rank
                candidates.append((score, rank, position, unit))

        if not candidates:
            first = units(top.text)[:2]
            return Generation(" ".join(_clean(u) for u in first) + " [1]")

        candidates.sort(reverse=True)
        best = candidates[0][0]
        chosen = [c for c in candidates if c[0] >= 0.6 * best][: self.max_sentences]
        chosen.sort(key=lambda item: (item[1], item[2]))  # ordem natural do texto
        parts = []
        seen = set()
        for _, rank, _, unit in chosen:
            cleaned = _clean(unit)
            if cleaned in seen:
                continue
            seen.add(cleaned)
            parts.append(f"{cleaned} [{rank + 1}]")
        return Generation(" ".join(parts))


class OpenAIChatLLM:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        client: httpx.Client | None = None,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.name = f"openai:{model}"
        self.temperature = temperature
        if client is None:
            import httpx

            client = httpx.Client(timeout=60.0)
        self._client = client
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def generate(self, question: str, results: list[SearchResult]) -> Generation:
        if not results:  # sem contexto, nem chama a API: economiza tokens
            return Generation(NOT_FOUND)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": build_messages(question, results),
        }
        response = self._client.post(self._url, headers=self._headers, json=payload)
        response.raise_for_status()
        body = response.json()
        text = body["choices"][0]["message"]["content"].strip()
        usage = {
            key: int(value)
            for key, value in (body.get("usage") or {}).items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
        }
        return Generation(text=text, usage=usage)
