"""Builds R0-R4 with the settings chosen on dev (results/*_selected.json)."""
import json

from src.answering import AnswerSystems
from src.chunking import chunk_passages
from src.config import RESULTS, ROOT
from src.generation import Generator
from src.neural import DenseRetriever, Embedder, HybridRetriever, RerankRetriever
from src.retrieval import BM25Retriever, TfidfRetriever, make_tokenizer

CACHE = ROOT / "data" / "cache"


def tokenizer_from(cfg: dict, variant: str):
    options = cfg["retrieval"]["tokenization_variants"][variant]
    return make_tokenizer(options["lowercase"], options["stopwords"], options["stem"])


def build_lexical(cfg: dict, texts: list[str]) -> dict:
    chosen = json.loads((RESULTS / "baselines_selected.json").read_text(encoding="utf-8"))
    r0, r1 = chosen["R0"], chosen["R1"]
    return {
        "R0": TfidfRetriever(texts, tokenizer_from(cfg, r0["tokenization"])),
        "R1": BM25Retriever(texts, tokenizer_from(cfg, r1["tokenization"]), r1["k1"], r1["b"]),
    }


def build_dense(cfg: dict, texts: list[str], embedder: Embedder, variant: str) -> DenseRetriever:
    options = cfg["retrieval"]["dense_variants"][variant]
    if options["split_over"] is None:
        chunks, parents = texts, list(range(len(texts)))
    else:
        chunks, parents = chunk_passages(texts, embedder.count_tokens, options["split_over"],
                                         options["overlap_sentences"])
    return DenseRetriever(chunks, parents, embedder)


def build_all(cfg: dict, texts: list[str], embedder: Embedder, variant: str | None = None,
              use_rerank_cache: bool = True) -> dict:
    """All five systems. `variant` picks how R2 cuts passages (default: config.yaml)."""
    variant = variant or cfg["retrieval"]["dense_variant"]
    chosen = json.loads((RESULTS / "neural_selected.json").read_text(encoding="utf-8"))
    systems = build_lexical(cfg, texts)
    systems["R2"] = build_dense(cfg, texts, embedder, variant)
    fusion = chosen["R3"][variant]
    systems["R3"] = HybridRetriever(systems["R1"], systems["R2"],
                                    fusion["constant"], fusion["depth"])
    model = cfg["reranker_model"]
    cache = CACHE / f"rerank_{model['revision'][:8]}.jsonl" if use_rerank_cache else None
    systems["R4"] = RerankRetriever(systems["R3"], texts, model,
                                    cfg["retrieval"]["rerank_candidates"], cache)
    return systems


def build_answer_systems(cfg: dict, passages) -> AnswerSystems:
    """S0-S4 with the retrievers above and the generator chosen in config.yaml."""
    texts = passages["text"].tolist()
    embedder = Embedder(cfg["embedding_model"], CACHE)
    generator = Generator(cfg["generators"][cfg["generation"]["model"]], CACHE)
    return AnswerSystems(passages["passage_id"].tolist(), texts, build_all(cfg, texts, embedder),
                         generator)
