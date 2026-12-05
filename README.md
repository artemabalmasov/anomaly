# Anomaly detection in international payments with isolation forests

This repo contains a reproducible study of unsupervised anomaly detection on cross-border payments:

* **`src/payments_gen.py`** generates synthetic international payments. It simulates 5k customers across 21 countries and 16 currencies over 120 days, and injects seven labelled anomaly families: amount spikes, structuring, high-risk corridors, account takeover, velocity bursts, FX-rate manipulation and currency mismatch.
* **`src/features.py`** computes causal, point-in-time behavioural features, using only each customer's own history up to the payment being scored.
* **`notebooks/isolation_forest_payments.ipynb`** benchmarks iForest, Extended IF, SCiForest, Fair-Cut Forest, density-scored IF, Deep Isolation Forest and ECOD. It also covers per-family recall, ablations, hyper-parameter sensitivity, alert explanations and false-positive analysis.
* **`whitepaper.md` / `whitepaper.pdf`** is the write-up: background, a review of recent methods, methodology, results and deployment guidance.
* **`papers/`** holds the reference list and the PDFs; `scripts/download_papers.sh` re-fetches them.
* **`course/`** is a 12-module course on the whitepaper's key points: lesson notebooks, a
  from-scratch Python library (iForest/EIF, ECOD, CUSUM/EWMA, PELT, RRCF, MMD, Benford, empirical
  Bayes, Adtributor) and 5 quiz questions per module. Modules 8-12 cover anomaly detection in
  **aggregate data**. See [`course/README.md`](course/README.md).

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python src/payments_gen.py --out data/payments.csv        # data only
.venv/bin/python scripts/build_notebook.py                           # (re)build notebook
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/isolation_forest_payments.ipynb
make course && make test                                             # course notebooks + tests
.venv/bin/python -m course.quiz M01                                  # take a quiz in the terminal
pandoc whitepaper.md -o whitepaper.pdf --pdf-engine=xelatex          # see Makefile
```

A full notebook run takes about 20 minutes on 8 CPU cores, and most of that is Deep IF. Every other model takes seconds.

## Layout

```
src/            generator + feature engineering
notebooks/      executed notebook
figures/        figures exported by the notebook (used by the whitepaper)
results/        metrics tables (CSV/JSON) exported by the notebook
papers/         reference list + PDFs
course/         course: library, quizzes, lesson notebooks, NYC taxi data
scripts/        notebook builders, course cell sources, paper downloader
tests/          course library and quiz tests
```

The data is fully synthetic. Country and currency parameters are illustrative, and the "high-risk" list is a toy list for simulation, not a compliance statement.
