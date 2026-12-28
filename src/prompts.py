"""Prompt wordings. Variants are compared on dev only (scripts/08_tune_generation.py).

The model must either answer from the numbered passages and cite one, or output the exact
code word below. A fixed code word makes refusals easy to detect.

Four lessons from first tries on dev:
  - Passages must not start with "[1]": the model then copied "[1]" as its whole answer.
  - The rules work better AFTER the passages, close to where the model starts writing.
  - No example sentence inside the rules: the model sometimes gave it as its answer.
  - No "like [1]" either: a third of the answers were then a bare "[1]" without any words.
    Asking for the sentence first and the number second fixed that, but the model cites less.
"""
ABSTAIN = "INSUFFICIENT_EVIDENCE"
SYSTEM = "You are a careful assistant that answers questions from the given passages."
RULES = (
    "Answer the question using only the passages above. First write the answer as one short "
    "complete sentence. After the sentence, add the number of the passage you used in square "
    "brackets.\n"
    f"If the passages do not contain the answer, write only {ABSTAIN}."
)
CLOSED_BOOK = (
    "Answer the question from your own knowledge, in one short complete sentence.\n"
    f"If you do not know the answer, write only {ABSTAIN}."
)

# Invented examples (not from SQuAD): one question to answer, and one to refuse.
EXAMPLE_PASSAGES = ["The Eiffel Tower was completed in 1889 for the World's Fair.",
                    "Lyon is a city in France known for its food."]
EXAMPLES = [("When was the Eiffel Tower completed?", "The Eiffel Tower was completed in 1889 [1]."),
            ("Who designed the city hall of Lyon?", ABSTAIN)]

VARIANTS = ("rules", "examples")        # rules only, or rules plus the two examples


def user_message(question: str, passages: list[str]) -> str:
    numbered = "\n\n".join(f"Passage {n}: {text}" for n, text in enumerate(passages, start=1))
    return f"{numbered}\n\n{RULES}\n\nQuestion: {question}"


def build_messages(question: str, passages: list[str], variant: str | None) -> list[dict]:
    """Chat messages for the generator. An empty passage list means closed-book (S1)."""
    if not passages:
        return [{"role": "system", "content": CLOSED_BOOK},
                {"role": "user", "content": f"Question: {question}"}]
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant: {variant}")
    messages = [{"role": "system", "content": SYSTEM}]
    if variant == "examples":
        for example_question, example_answer in EXAMPLES:
            messages += [{"role": "user", "content": user_message(example_question, EXAMPLE_PASSAGES)},
                         {"role": "assistant", "content": example_answer}]
    return messages + [{"role": "user", "content": user_message(question, passages)}]
