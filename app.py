"""EvidentQA demo: ask a question, and see the answer, its evidence and its scores.

Run:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py

It uses the same code and settings as the experiments. Questions and uploaded files are kept
in memory only, so the demo cannot change the cached results.
"""
import hashlib
import json

import pandas as pd
import streamlit as st

from src.answering import cited_numbers, is_abstention
from src.config import RESULTS, load_config
from src.data import load_passages
from src.faithfulness import FaithfulnessScorer, supported_share
from src.generation import Generator
from src.neural import Embedder
from src.prompts import build_messages
from src.systems import CACHE, build_all
from uploads import FILE_TYPES, DocumentError, build_passages, build_retrievers

RETRIEVERS = {
    "R4": "R4: hybrid + reranker (best)",
    "R3": "R3: hybrid (rank fusion)",
    "R2": "R2: dense (embeddings)",
    "R1": "R1: BM25",
    "R0": "R0: TF-IDF",
}
SCORE_MEANING = {
    "R4": "Reranker score: can be negative, higher is better.",
    "R3": "Fusion score, computed from the two rankings. Only the order matters.",
    "R2": "Cosine similarity between the question and the passage (its best chunk).",
    "R1": "BM25 score: sum of the weights of the shared words.",
    "R0": "Cosine similarity between TF-IDF vectors.",
}
# Hand-picked from the dev split to show typical behaviour, good and bad (with R4 retrieval).
EXAMPLES = {
    "Who is the founder of modern community organizing?": "good answer",
    "What Irish cities had Huguenot mayors in the 1600s and 1700s?": "good answer",
    "When was the authoritative Brockhaus Enzyklopädie written?": "right to refuse",
    "When was REM sleep discovered?": "refuses, but should answer",
    "Who replaced the Normans as the ruling class?": "bad answer that fools the checker",
}
SHOWN_IN_TABLE = 5


def respond(question: str, retriever, generator, scorer, passages: pd.DataFrame,
            n_passages: int, prompt: str, threshold: float) -> dict:
    """Retrieve, answer and check one question. Kept free of Streamlit so it can be tested."""
    hits = retriever.search(question, SHOWN_IN_TABLE)
    if not hits:
        # An empty passage list would switch the generator to closed-book mode (S1).
        return {"status": "nothing found", "hits": []}
    rows = [{**passages.iloc[i][["passage_id", "title", "text"]].to_dict(), "score": score}
            for i, score in hits]
    shown = [row["text"] for row in rows[:n_passages]]
    answer = generator.generate(build_messages(question, shown, prompt))["text"]
    result = {"status": "answered", "hits": rows, "n_shown": len(shown), "answer": answer,
              "cited": [n for n in cited_numbers(answer) if 1 <= n <= len(shown)]}
    if is_abstention(answer):
        return {**result, "status": "refused"}       # a refusal has no faithfulness score
    checks = scorer.entailments(answer, shown)
    score = supported_share([c["entailment"] for c in checks], threshold) if checks else 0.0
    return {**result, "checks": checks, "faithfulness": score}


@st.cache_resource(show_spinner="Loading the models (about a minute the first time)...")
def load_components():
    cfg = load_config()
    passages = load_passages()
    passages["title"] = passages["title"].str.replace("_", " ")
    embedder = Embedder(cfg["embedding_model"], CACHE)            # reuses saved passage vectors
    retrievers = build_all(cfg, passages["text"].tolist(), embedder, use_rerank_cache=False)
    embedder.cache_file = None                                    # do not save typed questions
    generator = Generator(cfg["generators"][cfg["generation"]["model"]])
    scorer = FaithfulnessScorer(cfg["nli_model"], cfg["faithfulness"]["window_sizes"])
    chosen = json.loads((RESULTS / "generation_selected.json").read_text(encoding="utf-8"))
    fusion = json.loads((RESULTS / "neural_selected.json").read_text(encoding="utf-8"))["R3"]
    return {"cfg": cfg, "passages": passages, "embedder": embedder, "retrievers": retrievers,
            "generator": generator, "scorer": scorer, "chosen": chosen,
            "fusion": fusion[cfg["retrieval"]["dense_variant"]],
            "threshold": cfg["faithfulness"]["threshold"]}


def uploaded_collection(models: dict):
    """Let the user upload files. Returns (passages, retrievers), or None if there are none yet."""
    uploads = st.file_uploader("Your documents (PDF, TXT or MD, in English)", type=FILE_TYPES,
                               accept_multiple_files=True)
    st.caption("Files stay in this computer's memory and are not saved. The scores in the README "
               "were measured on Wikipedia paragraphs, so answers may be worse on your documents.")
    if not uploads:
        st.session_state.pop("documents", None)               # forget files that were removed
        return None
    files = [(file.name, file.getvalue()) for file in uploads]
    key = [(name, hashlib.sha256(data).hexdigest()) for name, data in files]
    saved = st.session_state.get("documents")
    if saved is None or saved["key"] != key:                  # prepare each set of files once
        st.session_state.pop("documents", None)
        try:
            with st.spinner("Reading and indexing your documents..."):
                passages = build_passages(files, models["embedder"].count_tokens)
                retrievers = build_retrievers(models["cfg"], passages["text"].tolist(),
                                              models["embedder"], models["fusion"],
                                              models["retrievers"]["R4"])
        except DocumentError as error:
            st.error(str(error))
            return None
        saved = {"key": key, "passages": passages, "retrievers": retrievers}
        st.session_state["documents"] = saved
    st.success(f"Ready. Passages: {len(saved['passages'])}. Files: {len(files)}.")
    return saved["passages"], saved["retrievers"]


def plain(text: str) -> str:
    """Escape Markdown, so that "$5" or "*" in a passage is shown as it is."""
    for mark in "\\`*_{}[]()#+-!$~|<>:":
        text = text.replace(mark, "\\" + mark)
    return text


def show(result: dict, retriever: str, threshold: float) -> None:
    if result["status"] == "nothing found":
        st.warning("No passage shares a word with this question. Try other words, or R4.")
        return

    st.subheader("Answer")
    if result["status"] == "refused":
        st.info("The system refused: it found no answer in the passage it read.")
        st.caption("Refusals have no faithfulness score. They are counted separately.")
    else:
        st.markdown(f"**{plain(result['answer'])}**")
        if result["faithfulness"] < 1:
            st.warning("The passage does not fully support this answer. Do not rely on it.")
        left, right = st.columns(2)
        left.metric("Faithfulness", f"{result['faithfulness']:.0%}",
                    help="Share of the answer's sentences that the passage supports.")
        right.metric("Cites its passage", "Yes" if result["cited"] else "No")
        for check in result["checks"]:
            verdict = "Supported" if check["entailment"] >= threshold else "Not supported"
            st.markdown(f"**{verdict}** ({check['entailment']:.2f}, needs {threshold}): "
                        f"{plain(check['sentence'])}")
            st.caption(f"Closest evidence: {plain(check['premise'])}")
        st.caption("Faithful means backed by the passage. It does not mean the answer is true, "
                   "and the automatic check makes mistakes.")

    st.subheader("Evidence")
    for number, row in enumerate(result["hits"][:result["n_shown"]], start=1):
        with st.container(border=True):
            note = " (cited)" if number in result.get("cited", []) else ""
            st.markdown(f"**[{number}] {plain(row['title'])}**{note}")
            st.markdown(plain(row["text"]))

    st.subheader("What the retriever found")
    st.dataframe(pd.DataFrame([
        {"Rank": rank, "Source": row["title"], "Score": round(row["score"], 3),
         "Read by the generator": rank <= result["n_shown"], "Passage": row["text"]}
        for rank, row in enumerate(result["hits"], start=1)]), hide_index=True)
    st.caption(SCORE_MEANING[retriever])


def main() -> None:
    st.set_page_config(page_title="EvidentQA")
    st.title("EvidentQA")
    st.write("Answers questions from a document collection, and checks each answer against "
             "the evidence.")
    models = load_components()

    source = st.radio("Search in", ["Wikipedia paragraphs", "My documents"], horizontal=True)
    example, collection = None, (models["passages"], models["retrievers"])
    if source == "My documents":
        collection = uploaded_collection(models)
        if collection is None:
            return
    else:
        example = st.selectbox("Try an example", list(EXAMPLES), index=None,
                               format_func=lambda q: f"{q} ({EXAMPLES[q]})",
                               placeholder="Choose an example, or type your own question below")
    passages, retrievers = collection

    with st.form("ask"):
        question = st.text_input("Question", value=example or "", max_chars=300)
        retriever = st.selectbox("Retriever", list(RETRIEVERS), format_func=RETRIEVERS.get)
        asked = st.form_submit_button("Ask", type="primary")
    if asked and not question.strip():
        st.warning("Type a question first.")
    elif asked:
        with st.spinner("Searching, answering and checking (about 10 seconds)..."):
            result = respond(question.strip(), retrievers[retriever], models["generator"],
                             models["scorer"], passages, models["chosen"]["passages"],
                             models["chosen"]["prompt"], models["threshold"])
        show(result, retriever, models["threshold"])

    if source != "My documents":
        with st.expander("Articles you can ask about"):
            st.write(", ".join(sorted(passages["title"].unique())))


if __name__ == "__main__":
    main()
