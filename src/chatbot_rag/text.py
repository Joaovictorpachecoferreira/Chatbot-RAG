"""Normalização e tokenização de texto em português, sem dependências."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """
    a ao aos as ate com como da das de dela dele deles do dos e ela elas ele eles em
    entre era essa esse esta este eu foi for ha isso isto ja la lhe mais mas me mesmo
    meu minha muito na nas nao nem no nos o os ou para pela pelas pelo pelos por qual
    quais quando que quem se sem ser seu seus sua suas so sao tambem te tem tu um uma
    umas uns voce voces vou sobre posso pode podem preciso devo existe tenho qualquer
    quanto quanta quantos quantas onde porque significa serve funciona explique explica
    fale diga sei saber gostaria queria favor ser sao esta estao fica ficam fazer faz
    """.split()
)

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\"(])")


def normalize(text: str) -> str:
    """Minúsculas, sem acentos e com acidentes por extenso: 'Fá♯' -> 'fa sustenido'."""
    text = text.replace("♯", " sustenido ").replace("#", " sustenido ").replace("♭", " bemol ")
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(plain.split())


def singular(word: str) -> str:
    """Plural simples para singular: 'acordes' -> 'acorde', 'modos' -> 'modo'."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss") and not word.isdigit():
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Palavras relevantes do texto, mais um prefixo de 5 letras das palavras longas.

    O prefixo é um 'stemming' bem simples que aproxima variações da mesma palavra
    ('devolucao', 'devolver' e 'devolvido' compartilham 'devol'), enquanto a palavra
    inteira continua valendo mais quando aparece igual na pergunta e no documento.
    """
    tokens: list[str] = []
    for word in _TOKEN.findall(normalize(text)):
        if word in STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        word = singular(word)
        tokens.append(word)
        if len(word) > 5 and not word.isdigit():
            tokens.append(word[:5] + "*")
    return tokens


def content_words(text: str) -> list[str]:
    """Palavras relevantes, sem os prefixos gerados por ``tokenize``."""
    return [token for token in tokenize(text) if not token.endswith("*")]


def word_matches(word: str, terms: set[str]) -> bool:
    """A palavra (ou o prefixo dela) aparece no conjunto de termos?"""
    return word in terms or (len(word) > 5 and word[:5] + "*" in terms)


def tables_to_sentences(text: str) -> str:
    """Troca tabelas Markdown por frases, para a resposta ficar legível.

    ``| Colcheia | 1/2 | meio tempo |`` com o cabeçalho ``| Figura | Valor | Em 4/4 |``
    vira ``Figura Colcheia: Valor 1/2; Em 4/4 meio tempo.``
    """
    lines = text.splitlines()
    out: list[str] = []
    header: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            header = None
            out.append(line)
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            continue  # linha separadora |---|---|
        if header is None:
            header = cells
            continue
        pairs = [f"{h} {c}".strip() for h, c in zip(header[1:], cells[1:], strict=False) if c]
        label = f"{header[0]} {cells[0]}".strip()
        out.append(f"{label}: {'; '.join(pairs)}." if pairs else f"{label}.")
    return "\n".join(out)


def split_sentences(text: str) -> list[str]:
    """Quebra um parágrafo em frases, sem perder listas e títulos."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sentences.extend(part.strip() for part in _SENTENCE_END.split(line) if part.strip())
    return sentences
