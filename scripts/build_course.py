"""Build the course notebooks in course/notebooks/ from scripts/course_cells/mXX.py.

Each cell module defines TITLE, OBJECTIVES (list of str), PAPER (pointer into
whitepaper.md / references) and CELLS (list of ("md"|"code", source)). This
script adds a common header, a setup cell and a closing quiz section.

    python scripts/build_course.py            # build all
    python scripts/build_course.py M03 M09    # build some
"""
import importlib
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from course.questions import MODULES  # noqa: E402

SETUP = r"""
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "course" / "__init__.py").exists())
for p in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from course import quiz
from course.viz import style, SERIES, NORMAL, ANOMALY, INK2
style()
pd.set_option("display.precision", 3, "display.width", 140)
"""

QUIZ_MD = """
## Quiz

Five questions on this module. Write your answers into the dictionary and run the cell:
letters for multiple choice (`"b"`, or `"a,c"` when several apply) and numbers for numeric
questions. `quiz.reveal("{m}")` prints the answer key. You can also take the quiz in a terminal
with `python -m course.quiz {m}`.
"""


def build(module: str) -> Path:
    mod = importlib.import_module(f"course_cells.{module.lower()}")
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    objectives = "\n".join(f"* {o}" for o in mod.OBJECTIVES)
    header = (f"# {module} · {MODULES[module]}\n\n"
              f"*Course: Anomaly detection in payments, from isolation forests to aggregates.*\n\n"
              f"**You will learn to**\n\n{objectives}\n\n**Where this comes from:** {mod.PAPER}")
    cells = [nbf.v4.new_markdown_cell(header), nbf.v4.new_code_cell(SETUP.strip())]
    for kind, src in mod.CELLS:
        src = src.strip("\n")
        cells.append(nbf.v4.new_markdown_cell(src.strip()) if kind == "md" else nbf.v4.new_code_cell(src))
    cells.append(nbf.v4.new_markdown_cell(QUIZ_MD.format(m=module).strip()))
    cells.append(nbf.v4.new_code_cell(f'quiz.show("{module}")'))
    cells.append(nbf.v4.new_code_cell(
        f'my_answers = {{1: None, 2: None, 3: None, 4: None, 5: None}}\n_ = quiz.check("{module}", my_answers)'))
    cells.append(nbf.v4.new_code_cell(f'# quiz.reveal("{module}")'))
    nb.cells = cells
    out = ROOT / "course" / "notebooks" / f"{module.lower()}_{mod.SLUG}.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    mods = [a.upper() for a in sys.argv[1:]] or list(MODULES)
    for m in mods:
        print(build(m))
