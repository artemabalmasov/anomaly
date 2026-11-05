# Anomaly detection in international payments with isolation forests

This repo contains a reproducible study of unsupervised anomaly detection on cross-border payments:

* **`src/payments_gen.py`** generates synthetic international payments. It simulates 5k customers across 21 countries and 16 currencies over 120 days, and injects seven labelled anomaly families: amount spikes, structuring, high-risk corridors, account takeover, velocity bursts, FX-rate manipulation and currency mismatch.
* **`src/features.py`** computes causal, point-in-time behavioural features, using only each customer's own history up to the payment being scored.
* **`notebooks/isolation_forest_payments.ipynb`** benchmarks iForest, Extended IF, SCiForest, Fair-Cut Forest, density-scored IF, Deep Isolation Forest and ECOD. It also covers per-family recall, ablations, hyper-parameter sensitivity, alert explanations and false-positive analysis.
* **`whitepaper.md` / `whitepaper.pdf`** is the write-up: background, a review of recent methods, methodology, results and deployment guidance.
* **`papers/`** holds the reference list. `scripts/download_papers.sh` fetches the PDFs.

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python src/payments_gen.py --out data/payments.csv        # data only
.venv/bin/python scripts/build_notebook.py                           # (re)build notebook
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/isolation_forest_payments.ipynb
pandoc whitepaper.md -o whitepaper.pdf --pdf-engine=xelatex          # see Makefile
```

A full notebook run takes about 20 minutes on 8 CPU cores, and most of that is Deep IF. Every other model takes seconds.

## Layout

```
src/            generator + feature engineering
notebooks/      executed notebook
figures/        figures exported by the notebook (used by the whitepaper)
results/        metrics tables (CSV/JSON) exported by the notebook
papers/         reference list (PDFs downloaded locally, not committed)
scripts/        notebook builder, paper downloader
```

The data is fully synthetic. Country and currency parameters are illustrative, and the "high-risk" list is a toy list for simulation, not a compliance statement.
