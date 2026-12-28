"""Chunking rules, using words as "tokens" so the limits are easy to follow."""
from src.chunking import chunk_passages, chunk_text, split_sentences


def count_words(text: str) -> int:
    return len(text.split())


def test_split_sentences():
    assert split_sentences("One two. Three four? Five 1.5 six.") == [
        "One two.", "Three four?", "Five 1.5 six."]


def test_short_text_is_untouched():
    assert chunk_text("A b. C d.", count_words, 4, 1) == ["A b. C d."]


def test_chunks_overlap_by_one_sentence():
    text = "A b. C d. E f. G h."
    assert chunk_text(text, count_words, 4, 1) == ["A b. C d.", "C d. E f.", "E f. G h."]
    assert chunk_text(text, count_words, 4, 0) == ["A b. C d.", "E f. G h."]


def test_limit_always_holds_and_no_word_is_lost():
    text = "A b c. " + "Very " + "long " * 11 + "end. X y z. Q r."
    chunks = chunk_text(text, count_words, 5, 1)
    assert all(count_words(c) <= 5 for c in chunks)
    assert set(text.split()) == {w for c in chunks for w in c.split()}


def test_parent_map():
    chunks, parents = chunk_passages(["A b.", "A b. C d. E f.", "Z."], count_words, 4, 1)
    assert chunks == ["A b.", "A b. C d.", "C d. E f.", "Z."]
    assert parents == [0, 1, 1, 2]
