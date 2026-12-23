import pytest

from app.services import translator
from app.services.text_splitter import (
    Segment,
    chunk_by_token_limit,
    render,
    split_document,
)


def sentences(text):
    return [s.text for s in split_document(text) if s.translate]


def word_count(text):
    return len(text.split())


# --- sentence splitting -----------------------------------------------------


def test_english_sentences():
    assert sentences("Hello there. How are you? Fine!") == ["Hello there.", "How are you?", "Fine!"]


def test_hindi_danda_with_and_without_space():
    assert sentences("मेरा नाम राम है। आप कैसे हैं?") == ["मेरा नाम राम है।", "आप कैसे हैं?"]
    assert sentences("पहला वाक्य।दूसरा वाक्य॥तीसरा") == ["पहला वाक्य।", "दूसरा वाक्य॥", "तीसरा"]


def test_decimals_and_inner_dots_are_not_sentence_ends():
    assert sentences("Pi is 3.14 today. See example.com now") == ["Pi is 3.14 today.", "See example.com now"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I met Dr. Smith today. He was kind.", ["I met Dr. Smith today.", "He was kind."]),
        ("Mr. and Mrs. Patel arrived. They sat down.", ["Mr. and Mrs. Patel arrived.", "They sat down."]),
        ("Ask Prof. Rao. She knows.", ["Ask Prof. Rao.", "She knows."]),
        ("Bring fruit, e.g. apples. Or not.", ["Bring fruit, e.g. apples.", "Or not."]),
        ("Use one tool (i.e. a hammer) here. Done.", ["Use one tool (i.e. a hammer) here.", "Done."]),
        ("CASE: DR. NO. Next.", ["CASE: DR. NO.", "Next."]),
        (
            "Prices rose 3.5 percent in Dr. Lee's report. Then fell.",
            ["Prices rose 3.5 percent in Dr. Lee's report.", "Then fell."],
        ),
    ],
)
def test_common_abbreviations_do_not_end_a_sentence(text, expected):
    assert sentences(text) == expected


def test_word_that_merely_ends_like_an_abbreviation_still_ends_a_sentence():
    # "Mr." is an abbreviation; "Hamr." is not (only whole words count).
    assert sentences("It was by the Hamr. Next one.") == ["It was by the Hamr.", "Next one."]


def test_closing_quotes_stay_with_the_sentence():
    assert sentences('He said "stop." Then left.') == ['He said "stop."', "Then left."]


def test_paragraph_and_line_breaks_are_preserved_exactly():
    text = "First one. Second one.\n\nNew paragraph.\r\nNext line.  \n   Indented."
    segments = split_document(text)
    assert render(segments, [s.text for s in segments if s.translate]) == text
    assert sentences(text) == ["First one.", "Second one.", "New paragraph.", "Next line.", "Indented."]


def test_leading_and_trailing_whitespace_of_the_input_is_kept():
    segments = split_document("  Hello. Bye.  ")
    assert [s.text for s in segments if s.translate] == ["Hello.", "Bye."]
    assert render(segments, ["Bonjour.", "Salut."]) == "  Bonjour. Salut.  "


def test_danda_without_space_gets_a_space_in_output():
    segments = split_document("एक।दो")
    assert render(segments, ["One.", "Two."]) == "One. Two."


def test_render_replaces_in_order():
    segments = [
        Segment("A.", True),
        Segment(" ", False),
        Segment("B.", True),
        Segment("\n\n", False),
        Segment("C.", True),
    ]
    assert render(segments, ["x", "y", "z"]) == "x y\n\nz"


# --- token limit ------------------------------------------------------------


def test_short_sentence_is_one_chunk():
    assert chunk_by_token_limit("one two three", word_count, 5) == ["one two three"]


def test_long_sentence_splits_at_clauses_first():
    text = "alpha beta gamma, delta epsilon zeta, eta theta"
    chunks = chunk_by_token_limit(text, word_count, 4)
    assert chunks == ["alpha beta gamma,", "delta epsilon zeta,", "eta theta"]


def test_long_clause_splits_at_words_without_losing_any():
    words = [f"w{i}" for i in range(23)]
    chunks = chunk_by_token_limit(" ".join(words), word_count, 5)
    assert all(word_count(c) <= 5 for c in chunks)
    assert " ".join(chunks).split() == words


def test_text_without_spaces_is_split_between_characters():
    text = "x" * 50

    def count(t):  # 1 token per 10 characters
        return -(-len(t) // 10)

    chunks = chunk_by_token_limit(text, count, 2)
    assert all(count(c) <= 2 for c in chunks)
    assert "".join(chunks) == text


# --- end to end through translate_text with a fake model ---------------------


@pytest.mark.anyio
async def test_long_text_is_batched_and_layout_preserved(fake_models, monkeypatch):
    monkeypatch.setattr(translator, "BATCH_SIZE", 3)
    paragraph = " ".join(f"Sentence {i}." for i in range(7))
    text = f"{paragraph}\n\n{paragraph}"

    result = await translator.translate_text(text, "en", "fr")

    expected_paragraph = " ".join(f"[en-fr]Sentence {i}." for i in range(7))
    assert result == f"{expected_paragraph}\n\n{expected_paragraph}"
    batches = fake_models["Helsinki-NLP/opus-mt-en-fr"].batches
    assert [len(b) for b in batches] == [3, 3, 3, 3, 2]  # 14 sentences, batches of 3


@pytest.mark.anyio
async def test_sentence_over_token_limit_is_chunked_not_truncated(fake_models, monkeypatch):
    monkeypatch.setattr(translator, "MAX_INPUT_TOKENS", 6)  # fake tokenizer: words + 1
    words = [f"w{i}" for i in range(30)]
    text = " ".join(words)  # one sentence, 31 tokens

    result = await translator.translate_text(text, "en", "fr")

    inputs = [t for batch in fake_models["Helsinki-NLP/opus-mt-en-fr"].batches for t in batch]
    assert len(inputs) > 1
    assert all(len(t.split()) + 1 <= 6 for t in inputs)
    # Every word reached the model and the output; nothing was cut off.
    assert result.replace("[en-fr]", "").split() == words


@pytest.mark.anyio
async def test_pivot_keeps_sentence_and_paragraph_structure(fake_models):
    result = await translator.translate_text("पहला।दूसरा\n\nतीसरा", "hi", "fr")
    assert result == "[en-fr][hi-en]पहला। [en-fr][hi-en]दूसरा\n\n[en-fr][hi-en]तीसरा"
