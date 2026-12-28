"""EvidentQA online: browse the saved test answers, their evidence and their scores.

Run:  python -m streamlit run online/streamlit_app.py

It loads no models, so it fits free hosting. The full demo, which answers new questions and
reads uploaded files, is app.py in the main folder.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).with_name("saved_answers.json")
REPOSITORY = "https://github.com/lara-taan/EvidentQA"
SYSTEMS = {
    "S3": "S3: hybrid search + reranker + generator (full system)",
    "S2": "S2: BM25 + generator",
    "S4": "S4: gold passage + generator (oracle)",
    "S1": "S1: generator without passages",
    "S0": "S0: BM25, copies a sentence (no generator)",
}
RETRIEVERS = {"R0": "TF-IDF", "R1": "BM25", "R2": "Dense", "R3": "Hybrid", "R4": "Hybrid + reranker"}
FILTERS = {
    "All answers": lambda q, a: True,
    "Flagged as not fully supported": lambda q, a: a.get("faithfulness", 1) < 1,
    "Supported, but no gold answer in it": lambda q, a: (
        q["answerable"] and not a["has_gold"] and a.get("faithfulness", 0) == 1),
    "Refused": lambda q, a: a["refused"],
    "Unanswerable, but answered": lambda q, a: not q["answerable"] and not a["refused"],
}


@st.cache_data
def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def outcome(question: dict, answer: dict) -> str:
    """Compare the answer with the dataset's label, separately from faithfulness."""
    if not question["answerable"]:
        return "Right to refuse" if answer["refused"] else "Should have refused"
    if answer["refused"]:
        return "Should have answered"
    return "Contains a gold answer" if answer["has_gold"] else "No gold answer in it"


def plain(text: str) -> str:
    """Escape Markdown, so that "$5" or "*" in a passage is shown as it is."""
    for mark in "\\`*_{}[]()#+-!$~|<>:":
        text = text.replace(mark, "\\" + mark)
    return text


def show(question: dict, system: str, data: dict) -> None:
    answer = question["systems"][system]
    st.subheader("Answer")
    if answer["refused"]:
        st.info("The system refused: it said the evidence was insufficient.")
    else:
        st.markdown(f"**{plain(answer['answer'])}**")
        if answer.get("faithfulness", 1) < 1:
            st.warning("The passage does not fully support this answer. Do not rely on it.")

    left, right = st.columns(2)
    scored = "faithfulness" in answer
    left.metric("Faithfulness (automatic)", f"{answer['faithfulness']:.0%}" if scored else "Not scored",
                help="Share of the answer's sentences that the passage supports. Refusals, and "
                     "answers written without a passage, are not scored.")
    right.metric("Cites its passage", "Yes" if answer["cited"] else "No")
    if scored:
        st.caption(f"Lowest sentence score: {answer['min_entailment']:.2f} (a sentence needs "
                   f"{data['threshold']}). Faithful means backed by the passage. It does not mean "
                   "the answer is true, and the automatic check makes mistakes.")

    st.subheader("Compared with the dataset")
    st.markdown(f"**{outcome(question, answer)}**")
    if question["answerable"]:
        st.markdown("Gold answers: " + plain("; ".join(dict.fromkeys(question["gold_answers"]))))
    else:
        st.markdown("The dataset marks this question as unanswerable from its passage.")

    st.subheader("Evidence")
    if not answer["passages"]:
        st.markdown("None: this system answers without reading a passage.")
    for number, passage_id in enumerate(answer["passages"], start=1):
        passage = data["passages"][passage_id]
        with st.container(border=True):
            st.markdown(f"**[{number}] {plain(passage['title'])}**"
                        + (" (cited)" if number in answer["cited"] else ""))
            st.markdown(plain(passage["text"]))

    if question["answerable"]:
        st.subheader("Where each retriever ranked the gold passage")
        st.dataframe(pd.DataFrame([
            {"Retriever": f"{r}: {name}", "Rank": str(question["gold_ranks"][r] or "Not in the top 10")}
            for r, name in RETRIEVERS.items()]), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="EvidentQA")
    data = load()
    st.title("EvidentQA")
    st.write("Answers questions from a document collection, and checks each answer against "
             "the evidence.")
    st.info(f"This page shows **saved results** for the {len(data['questions'])} questions of the "
            "final test. It runs no model, so you cannot type a new question here. "
            f"[Run the full demo from GitHub]({REPOSITORY}#installation-and-usage) for that.")

    system = st.selectbox("System", list(SYSTEMS), format_func=SYSTEMS.get)
    wanted = st.selectbox("Show", list(FILTERS))
    found = [i for i, q in enumerate(data["questions"])
             if system in q["systems"] and FILTERS[wanted](q, q["systems"][system])]
    if not found:
        st.warning("No saved answer matches. Choose another system or filter.")
        return
    chosen = st.selectbox(f"Question ({len(found)} found)", found, format_func=lambda i: (
        f"{data['questions'][i]['article']}: {data['questions'][i]['question']}"))
    show(data["questions"][chosen], system, data)
    st.caption("Questions and passages: SQuAD 2.0 (Wikipedia text), CC BY-SA 4.0.")


if __name__ == "__main__":
    main()
