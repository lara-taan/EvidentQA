"""Cuts long passages into overlapping pieces that fit in the embedding model.

Every chunk remembers its parent passage, because retrieval is scored on passages.
"""
import re


def split_sentences(text: str) -> list[str]:
    """Cut after . ! or ? when a capital letter, digit, quote or bracket follows.

    A simple rule: it sometimes cuts after an abbreviation ("Dr. Smith"). That only moves a
    chunk border slightly, and the overlap between chunks limits the damage.
    """
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)


def split_long_sentence(sentence: str, count_tokens, max_tokens: int) -> list[str]:
    """Rare fallback: a single sentence over the limit is cut between words."""
    pieces, current = [], []
    for word in sentence.split():
        if current and count_tokens(" ".join(current + [word])) > max_tokens:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    return pieces + [" ".join(current)]


def chunk_text(text: str, count_tokens, max_tokens: int, overlap_sentences: int) -> list[str]:
    """Return [text] if it fits. Otherwise pack whole sentences into chunks up to the limit.

    Each new chunk starts by repeating the last `overlap_sentences` of the previous one, so
    a fact spread over two neighbouring sentences is not lost at the border.
    """
    if count_tokens(text) <= max_tokens:
        return [text]
    sentences = []
    for sentence in split_sentences(text):
        if count_tokens(sentence) > max_tokens:
            sentences += split_long_sentence(sentence, count_tokens, max_tokens)
        else:
            sentences.append(sentence)

    chunks, current = [], []
    for sentence in sentences:
        if current and count_tokens(" ".join(current + [sentence])) > max_tokens:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            # Skip the overlap when it leaves no room for the new sentence.
            if current and count_tokens(" ".join(current + [sentence])) > max_tokens:
                current = []
        current.append(sentence)
    return chunks + [" ".join(current)]


def chunk_passages(texts: list[str], count_tokens, max_tokens: int,
                   overlap_sentences: int) -> tuple[list[str], list[int]]:
    """Chunk every passage. parents[i] is the index of the passage that chunk i came from."""
    chunks, parents = [], []
    for index, text in enumerate(texts):
        for chunk in chunk_text(text, count_tokens, max_tokens, overlap_sentences):
            chunks.append(chunk)
            parents.append(index)
    return chunks, parents
