"""Neural retrievers: R2 = dense, R3 = hybrid (BM25 + dense), R4 = hybrid + reranker.

All have the same search() and search_many() as the lexical retrievers.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.retrieval import top_k


class Embedder:
    """Turns texts into vectors, and keeps them on disk so each text is embedded only once."""

    def __init__(self, model_cfg: dict, cache_dir: Path | None):
        self.model = SentenceTransformer(model_cfg["hf_id"], revision=model_cfg["revision"],
                                         device="cpu")
        self.model.max_seq_length = model_cfg["max_tokens"]
        self.cache_file = None
        self.vectors: dict[str, np.ndarray] = {}
        if cache_dir:
            # The model version is in the name: another model never reuses these vectors.
            self.cache_file = Path(cache_dir) / f"embeddings_{model_cfg['revision'][:8]}.npz"
            if self.cache_file.exists():
                saved = np.load(self.cache_file)
                self.vectors = dict(zip(saved["keys"].tolist(), saved["vectors"]))

    def count_tokens(self, text: str) -> int:
        """Length in the model's own tokens, including its 2 special tokens."""
        return len(self.model.tokenizer(text, truncation=False, verbose=False)["input_ids"])

    def compute(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings gives vectors of length 1, so dot product = cosine similarity
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.cache_file is None:
            return self.compute(texts)
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self.vectors}
        if missing:
            self.vectors.update(zip(missing, self.compute(list(missing.values()))))
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache_file, keys=np.array(list(self.vectors)),
                     vectors=np.stack(list(self.vectors.values())))
        return np.stack([self.vectors[k] for k in keys])


class DenseRetriever:
    """R2. Compares meaning instead of words: cosine similarity between text vectors.

    The search is exact (every chunk is compared). A passage scores as its best chunk, which
    also merges chunks of the same passage before any rank is computed.
    """

    def __init__(self, chunks: list[str], parents: list[int], embedder: Embedder):
        self.embedder = embedder
        self.chunk_vectors = embedder.encode(chunks)
        # Chunks of a passage are neighbours; this is where each passage starts.
        self.starts = np.flatnonzero(np.diff(parents, prepend=-1))

    def search_many(self, questions: list[str], k: int) -> list[list[tuple[int, float]]]:
        similarity = self.chunk_vectors @ self.embedder.encode(questions).T   # chunks x questions
        best_chunk = np.maximum.reduceat(similarity, self.starts, axis=0)     # passages x questions
        return [top_k(best_chunk[:, j], k) for j in range(len(questions))]

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        return self.search_many([question], k)[0]


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int) -> list[tuple[int, float]]:
    """Merge rankings using positions only: score = sum of 1 / (constant + rank).

    BM25 scores and cosines are on different scales, so adding them would be meaningless;
    ranks are always comparable. A larger constant makes top positions less dominant.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (constant + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))   # ties: lower index


class HybridRetriever:
    """R3. Fuses the top `depth` passages of BM25 and of dense search."""

    def __init__(self, lexical, dense, constant: int, depth: int):
        self.lexical, self.dense = lexical, dense
        self.constant, self.depth = constant, depth

    def search_many(self, questions: list[str], k: int) -> list[list[tuple[int, float]]]:
        pairs = zip(self.lexical.search_many(questions, self.depth),
                    self.dense.search_many(questions, self.depth))
        return [reciprocal_rank_fusion([[i for i, _ in a], [i for i, _ in b]], self.constant)[:k]
                for a, b in pairs]

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        return self.search_many([question], k)[0]


class RerankRetriever:
    """R4. A cross-encoder re-reads R3's best candidates and reorders them.

    The dense model embeds question and passage separately; a cross-encoder reads both
    together. That is more precise but far slower, so it only sees a few candidates. It can
    never recover a passage that R3 left out of them.

    Whole passages are given to it: its limit is 512 tokens, which few passages exceed.
    """

    def __init__(self, base, texts: list[str], model_cfg: dict, candidates: int,
                 cache_file: Path | None = None):
        self.base, self.texts, self.candidates = base, texts, candidates
        self.model = CrossEncoder(model_cfg["hf_id"], revision=model_cfg["revision"], device="cpu")
        self.cache_file = cache_file
        self.cached: dict[str, dict[int, float]] = {}
        if cache_file and cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cached[row["question"]] = {int(i): s for i, s in row["scores"].items()}

    def score(self, question: str, passages: list[int]) -> dict[int, float]:
        """Score candidates. Each question is saved at once, so a stopped run can resume."""
        known = self.cached.get(question, {})
        missing = [i for i in passages if i not in known]
        if missing:
            new = self.model.predict([(question, self.texts[i]) for i in missing],
                                     show_progress_bar=False)
            known = {**known, **{i: float(s) for i, s in zip(missing, new)}}
            if self.cache_file:
                self.cached[question] = known
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_file.open("a", encoding="utf-8") as file:
                    file.write(json.dumps({"question": question, "scores": known}) + "\n")
        return {i: known[i] for i in passages}

    def search_many(self, questions: list[str], k: int) -> list[list[tuple[int, float]]]:
        results = []
        for question, hits in zip(questions, self.base.search_many(questions, self.candidates)):
            scores = self.score(question, [i for i, _ in hits])
            # sorted() keeps R3's order when two scores are equal
            results.append(sorted(scores.items(), key=lambda pair: -pair[1])[:k])
        return results

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        return self.search_many([question], k)[0]
