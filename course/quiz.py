"""Quiz engine: five questions per module, usable in notebooks or on the command line.

Notebook use::

    from course import quiz
    quiz.show("M02")                         # print the five questions
    quiz.check("M02", {1: "b", 2: 10.24})    # grade your answers, with explanations
    quiz.reveal("M02")                       # answer key

Command line::

    python -m course.quiz            # list modules
    python -m course.quiz M02        # take the quiz interactively
    python -m course.quiz --all      # every module, one after another

Question kinds: ``mc`` (one letter), ``multi`` (several letters, e.g. "a,c"),
``numeric`` (a number, graded with a tolerance).
"""
from __future__ import annotations

import sys
import textwrap

from .questions import MODULES, QUESTIONS

LETTERS = "abcdefgh"


def questions(module: str) -> list[dict]:
    qs = [q for q in QUESTIONS if q["module"] == module.upper()]
    if not qs:
        raise KeyError(f"unknown module {module!r}; choose from {', '.join(MODULES)}")
    return qs


def _fmt(q: dict, i: int) -> str:
    wrap = lambda s, ind="": textwrap.fill(s, 96, initial_indent=ind, subsequent_indent=ind)  # noqa: E731
    out = [wrap(f"Q{i}. {q['prompt']}")]
    if q["kind"] == "multi":
        out.append("    (select all that apply, e.g. 'a,c')")
    if q["kind"] == "numeric":
        out.append(f"    (numeric answer, tolerance +/- {q.get('tol', 0.01)})")
    for letter, choice in zip(LETTERS, q.get("choices", [])):
        out.append(wrap(f"{letter}) {choice}", "    "))
    return "\n".join(out)


def show(module: str) -> None:
    print(f"=== {module.upper()}: {MODULES[module.upper()]} ===\n")
    for i, q in enumerate(questions(module), 1):
        print(_fmt(q, i) + "\n")


def is_correct(q: dict, answer) -> bool:
    if answer is None:
        return False
    if q["kind"] == "numeric":
        try:
            return abs(float(answer) - q["answer"]) <= q.get("tol", 0.01)
        except (TypeError, ValueError):
            return False
    given = {a.strip().lower() for a in str(answer).replace(" ", "").split(",") if a.strip()}
    expected = set(q["answer"]) if q["kind"] == "multi" else {q["answer"]}
    return given == expected


def _key(q: dict) -> str:
    if q["kind"] == "numeric":
        return f"{q['answer']:.4g}"
    return ",".join(q["answer"]) if q["kind"] == "multi" else q["answer"]


def check(module: str, answers: dict) -> int:
    """Grade ``answers`` ({question number: answer}); prints feedback, returns the score."""
    score = 0
    for i, q in enumerate(questions(module), 1):
        a = answers.get(i)
        ok = is_correct(q, a)
        score += ok
        mark = "not answered" if a is None else ("correct" if ok else f"incorrect (answer: {_key(q)})")
        print(f"Q{i}: {mark}")
        if a is not None:
            print(textwrap.fill(q["explain"], 96, initial_indent="    ", subsequent_indent="    "))
    print(f"\nScore {score}/{len(questions(module))}")
    return score


def reveal(module: str) -> None:
    for i, q in enumerate(questions(module), 1):
        print(f"Q{i}: {_key(q)}")
        print(textwrap.fill(q["explain"], 96, initial_indent="    ", subsequent_indent="    "))


def run(module: str) -> int:
    """Interactive quiz on stdin."""
    print(f"\n=== {module.upper()}: {MODULES[module.upper()]} ===\n")
    score = 0
    qs = questions(module)
    for i, q in enumerate(qs, 1):
        print(_fmt(q, i))
        a = input("your answer> ").strip()
        ok = is_correct(q, a)
        score += ok
        print(("  correct. " if ok else f"  incorrect, answer {_key(q)}. ")
              + textwrap.fill(q["explain"], 96, subsequent_indent="  ") + "\n")
    print(f"Score {score}/{len(qs)}\n")
    return score


def main(argv: list[str]) -> None:
    if not argv:
        for m, title in MODULES.items():
            print(f"{m}  {title}")
        print("\nusage: python -m course.quiz M01 | --all")
        return
    mods = list(MODULES) if argv[0] == "--all" else [a.upper() for a in argv]
    total = sum(run(m) for m in mods)
    print(f"Total {total}/{5 * len(mods)}")


if __name__ == "__main__":
    main(sys.argv[1:])
