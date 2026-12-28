"""Cleaning and splitting rules checked on a tiny invented dataset."""
import pandas as pd

from src.data import build_passages, build_questions, drop_cross_split_repeats, split_articles


def raw_row(qid, title, context, question, answers):
    return {"id": qid, "title": title, "context": context, "question": question,
            "answers": {"text": answers}}


RAW = pd.DataFrame([
    raw_row("1", "A", "First  text.", "Who?", ["Ann"]),
    raw_row("2", "A", "First text.", "who", ["Ann", "Ann B"]),   # repeat, same label
    raw_row("3", "A", "Second text.", "When?", ["1900"]),
    raw_row("4", "A", "Second text.", "When?", []),              # repeat, conflicting label
    raw_row("5", "B", "Third text.", "Where?", []),
])


def test_passages_are_unique():
    passages = build_passages(RAW)
    assert list(passages["text"]) == ["First text.", "Second text.", "Third text."]
    assert list(passages["passage_id"]) == ["p0000", "p0001", "p0002"]


def test_repeated_questions():
    questions, counts = build_questions(RAW, build_passages(RAW))
    assert list(questions["question_id"]) == ["1", "5"]
    assert questions.iloc[0]["answers"] == ["Ann", "Ann B"]
    assert list(questions["gold_passage_id"]) == ["p0000", "p0002"]
    assert counts == {"repeated_questions_merged": 1, "conflicting_label_questions_dropped": 2}


def test_split_is_by_article_and_repeatable():
    titles = [f"t{i}" for i in range(35)]
    split = split_articles(titles, 0.35, seed=42)
    assert sum(s == "dev" for s in split.values()) == 12
    assert split == split_articles(list(reversed(titles)) * 2, 0.35, seed=42)
    assert split != split_articles(titles, 0.35, seed=43)


def test_cross_split_repeats_leave_dev_only():
    questions = pd.DataFrame({"question": ["Who is X?", "who is x", "Other?"],
                              "split": ["dev", "test", "dev"]})
    cleaned, dropped = drop_cross_split_repeats(questions)
    assert dropped == 1
    assert list(cleaned["question"]) == ["who is x", "Other?"]
