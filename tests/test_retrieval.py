"""Tokenizer and retrievers checked on tiny examples."""
import math

import pytest

from src.retrieval import BM25Retriever, TfidfRetriever, make_tokenizer

plain = make_tokenizer(lowercase=True, stopwords=False, stem_words=False)
TEXTS = ["cat cat dog", "dog bird", "fish"]


def test_tokenizer_options():
    text = "The Normans invaded!"
    assert make_tokenizer(False, False, False)(text) == ["The", "Normans", "invaded"]
    assert make_tokenizer(True, True, False)(text) == ["normans", "invaded"]
    assert make_tokenizer(True, True, True)(text) == ["norman", "invad"]


def test_bm25_matches_hand_calculation():
    k1, b = 1.5, 0.75
    # "cat": in 1 of 3 passages, twice in passage 0 (3 words; the average length is 2)
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * (k1 + 1) / (2 + k1 * (1 - b + b * 3 / 2))
    hits = BM25Retriever(TEXTS, plain, k1, b).search("cat", 3)
    assert hits == [(0, pytest.approx(expected))]     # the other passages score 0


@pytest.mark.parametrize("retriever", [
    TfidfRetriever(TEXTS, plain), BM25Retriever(TEXTS, plain, 1.5, 0.75)])
def test_search(retriever):
    assert retriever.search("bird", 3)[0][0] == 1
    assert len(retriever.search("dog", 3)) == 2      # passages with score 0 are left out
    assert len(retriever.search("dog", 1)) == 1
    assert retriever.search("unicorn", 3) == []
    assert retriever.search_many(["bird", "dog"], 3) == [
        retriever.search("bird", 3), retriever.search("dog", 3)]
