from chatbot_rag.text import (
    content_words,
    normalize,
    split_sentences,
    tables_to_sentences,
    tokenize,
    word_matches,
)


def test_normalize_removes_accents_and_maps_accidentals():
    assert normalize("Tríade Fá♯") == "triade fa sustenido"
    assert "bemol" in normalize("Si♭")


def test_tokenize_drops_stopwords_and_adds_prefixes():
    tokens = tokenize("O que são as escalas pentatônicas?")
    assert "escala" in tokens
    assert "pentatonica" in tokens
    assert "penta*" in tokens
    assert "que" not in tokens


def test_content_words_have_no_prefix_tokens():
    assert all(not w.endswith("*") for w in content_words("Explique a harmonia funcional"))


def test_word_matches_by_prefix():
    assert word_matches("dominantes", {"domin*"})
    assert not word_matches("escala", {"acorde"})


def test_tables_become_sentences():
    table = "| Figura | Tempos |\n|---|---|\n| Semínima | 1 |\n| Colcheia | 1/2 |"
    text = tables_to_sentences(table)
    assert "Figura Colcheia: Tempos 1/2." in text
    assert "---" not in text


def test_split_sentences():
    assert split_sentences("Primeira frase. Segunda frase!") == ["Primeira frase.", "Segunda frase!"]
