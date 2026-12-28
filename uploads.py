"""Lets the demo search a user's own documents (PDF, text or Markdown).

Steps: read the text -> cut it into passages -> build the same five retrievers as R0-R4.

This file is outside src/ on purpose: it is a demo feature, not part of the experiments, and
the test lock covers src/. Everything stays in memory; no uploaded text is written to disk.
"""
import copy
import io
import logging
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from src.chunking import chunk_text
from src.neural import HybridRetriever
from src.systems import build_dense, build_lexical

logging.getLogger("pypdf").setLevel(logging.CRITICAL)     # hide harmless notes about PDF fonts

FILE_TYPES = ["pdf", "txt", "md"]
PASSAGE_TOKENS = 200        # close to the Wikipedia passages, and under the 256-token limit
OVERLAP_SENTENCES = 1
MAX_PASSAGES = 600          # keeps preparation to about a minute or less on a laptop CPU


class DocumentError(Exception):
    """A problem to show to the user, in plain words."""


def read_document(name: str, data: bytes) -> list[tuple[str, list[str]]]:
    """Return [(label, blocks of text)]: one entry per PDF page, or one for a text file."""
    if Path(name).suffix.lower() == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError(f"{name} is protected by a password.")
            pages = [page.extract_text() or "" for page in reader.pages]
        except DocumentError:
            raise
        except Exception as error:               # damaged files fail in many different ways
            raise DocumentError(f"{name} could not be read as a PDF.") from error
        # Line breaks in a PDF follow the page layout, not paragraphs, so they are removed.
        sections = [(f"{name}, page {number}", [" ".join(text.split())])
                    for number, text in enumerate(pages, start=1)]
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")          # older Windows files
        paragraphs = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
        sections = [(name, [" ".join(p.split()) for p in paragraphs])]

    sections = [(label, [b for b in blocks if b]) for label, blocks in sections]
    sections = [(label, blocks) for label, blocks in sections if blocks]
    if not sections:
        raise DocumentError(f"No text found in {name}. Scanned pages are pictures, so they "
                            "cannot be read.")
    return sections


def cut_into_passages(blocks: list[str], count_tokens) -> list[str]:
    """Join short neighbouring blocks (a heading and its paragraph), and cut long ones."""
    passages, current = [], ""
    for block in blocks:
        joined = f"{current} {block}".strip()
        if count_tokens(joined) <= PASSAGE_TOKENS:
            current = joined
            continue
        if current:
            passages.append(current)
        *finished, current = chunk_text(block, count_tokens, PASSAGE_TOKENS, OVERLAP_SENTENCES)
        passages += finished
    return passages + [current] if current else passages


def build_passages(files: list[tuple[str, bytes]], count_tokens) -> pd.DataFrame:
    """One row per passage, with the same columns as the Wikipedia passages."""
    rows = [{"title": label, "text": text} for name, data in files
            for label, blocks in read_document(name, data)
            for text in cut_into_passages(blocks, count_tokens)]
    if len(rows) > MAX_PASSAGES:
        raise DocumentError(f"These files make {len(rows)} passages. The limit is {MAX_PASSAGES}: "
                            "upload fewer or shorter files.")
    passages = pd.DataFrame(rows)
    passages.insert(0, "passage_id", [f"u{i:04d}" for i in range(len(passages))])
    return passages


def build_retrievers(cfg: dict, texts: list[str], embedder, fusion: dict, reranker) -> dict:
    """R0-R4 on new texts, with the settings chosen on SQuAD and the models already loaded."""
    systems = build_lexical(cfg, texts)
    systems["R2"] = build_dense(cfg, texts, embedder, cfg["retrieval"]["dense_variant"])
    systems["R3"] = HybridRetriever(systems["R1"], systems["R2"], fusion["constant"], fusion["depth"])
    systems["R4"] = copy.copy(reranker)          # shares the loaded model, not the passages
    systems["R4"].base, systems["R4"].texts, systems["R4"].cached = systems["R3"], texts, {}
    return systems
