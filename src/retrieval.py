"""Lexical (word-matching) retrievers: R0 = TF-IDF, R1 = BM25.

Both follow the same steps: turn text into tokens, build a passage x word matrix once,
then score every passage for a question. With about 1,200 passages this takes
milliseconds, so a vector database would add complexity without any benefit.
"""
import re
from functools import lru_cache

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Short standard list (the default English list of the Lucene search engine). It keeps
# question words such as "who" and "when".
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split()
)
_stemmer = SnowballStemmer("english")


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """Reduce a word to its root ("invaded" -> "invad"). Cached because words repeat a lot."""
    return _stemmer.stem(word)


def make_tokenizer(lowercase: bool, stopwords: bool, stem_words: bool):
    """Return a function text -> list of tokens, with the chosen cleaning steps."""
    def tokenize(text: str) -> list[str]:
        if lowercase:
            text = text.lower()
        tokens = re.findall(r"[^\W_]+", text)      # runs of letters/digits, accents included
        if stopwords:
            tokens = [t for t in tokens if t.lower() not in STOPWORDS]
        if stem_words:
            tokens = [stem(t) for t in tokens]
        return tokens
    return tokenize


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Best k (passage index, score) pairs. Ties go to the lower index, so runs repeat exactly.

    Passages scoring 0 share no word with the question. They are left out: otherwise a
    gold passage could count as "found" only because of its position in the list.
    """
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


class LexicalRetriever:
    """Searching, shared by both methods. Subclasses build `vectorizer` and `matrix`."""

    def search_many(self, questions: list[str], k: int) -> list[list[tuple[int, float]]]:
        """Score all questions in one matrix product: much faster than one by one."""
        queries = self.vectorizer.transform(questions)
        scores = (self.matrix @ queries.T).toarray()          # passages x questions
        return [top_k(scores[:, j], k) for j in range(len(questions))]

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        return self.search_many([question], k)[0]


class TfidfRetriever(LexicalRetriever):
    """R0. Rare words weigh more (IDF); passages are ranked by cosine similarity."""

    def __init__(self, texts: list[str], tokenizer):
        self.vectorizer = TfidfVectorizer(analyzer=tokenizer)
        self.matrix = self.vectorizer.fit_transform(texts)   # rows have length 1, so a
        # dot product with a question (also length 1) is the cosine similarity


class BM25Retriever(LexicalRetriever):
    """R1. Like TF-IDF, with two corrections:

    k1: repeating a word helps less and less (the 10th mention adds little).
    b:  long passages are penalised, since they contain more words by chance.

    score(q, d) = sum over question words w of
        idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / average_len))
    idf(w) = ln(1 + (N - df + 0.5) / (df + 0.5))
    """

    def __init__(self, texts: list[str], tokenizer, k1: float, b: float):
        self.vectorizer = CountVectorizer(analyzer=tokenizer)
        counts = self.vectorizer.fit_transform(texts).tocoo()
        n_passages = counts.shape[0]
        lengths = np.bincount(counts.row, weights=counts.data, minlength=n_passages)
        doc_freq = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log(1 + (n_passages - doc_freq + 0.5) / (doc_freq + 0.5))

        # Every (passage, word) weight is computed once here, so searching is just a sum.
        tf = counts.data
        length_factor = 1 - b + b * lengths[counts.row] / lengths.mean()
        weights = idf[counts.col] * tf * (k1 + 1) / (tf + k1 * length_factor)
        self.matrix = sparse.csr_matrix((weights, (counts.row, counts.col)), shape=counts.shape)
