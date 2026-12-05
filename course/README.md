# Course: anomaly detection in payments, from isolation forests to aggregates

This is a hands-on course built around the key points of [`whitepaper.md`](../whitepaper.md) and
its reference papers ([`papers/`](../papers)). It has 12 modules, each a lesson notebook with
theory, runnable code and figures, followed by a **5-question quiz**. Modules 8 to 12 focus on
**anomaly detection in aggregate data**: groups, time series of totals, distributions, rates,
multidimensional cubes and streams.

Everything the notebooks use is implemented in readable Python in this package. Where a library
version exists, the notebooks check the from-scratch version against it.

## Syllabus

| # | Module | Key ideas | Data | Notebook |
|---|---|---|---|---|
| M01 | Framing anomalies and evaluating under an alert budget | point / contextual / collective; base-rate fallacy; ROC-AUC vs AP; recall at a 2% budget; row vs event recall; transductive vs clean fitting | toy series, payments | [m01](notebooks/m01_framing_and_evaluation.ipynb) |
| M02 | Isolation Forest from first principles | c(n), height limit, s(x) = 2^(-E[h]/c(ψ)); one tree drawn; convergence; swamping and masking vs ψ | 2-D toys | [m02](notebooks/m02_isolation_forest_from_scratch.ipynb) |
| M03 | Variants: Extended IF, SCiForest, Fair-Cut, density | axis-parallel artefacts; oblique cuts; guided splits over-specialise; per-family recall | 2-D toys, payments | [m03](notebooks/m03_forest_variants.ipynb) |
| M04 | Beyond trees: Deep IF, ECOD, foundation models | random non-linear representations; ECOD from scratch; the independence blind spot; small real benchmark; zero-shot FoMo-0D and LLM detectors | 2-D toys, **breast cancer (real)** | [m04](notebooks/m04_deep_if_ecod_and_beyond.ipynb) |
| M05 | Features beat algorithms | raw AP 0.02 vs behavioural 0.70; causal point-in-time features; leakage inflates AP to 0.80; why amount spikes are hard | payments | [m05](notebooks/m05_features_beat_algorithms.ipynb) |
| M06 | Explaining alerts and taming false positives | counterfactual and DIFFI-style attributions; novelty flags cause 75% of false positives; leave-one-feature-out | payments | [m06](notebooks/m06_explanations_and_false_positives.ipynb) |
| M07 | Ensembles, rank fusion, case-level alerting | complementarity; mean-rank vs max-rank; customer-day cases lift event recall from 0.61 to 0.81 | payments | [m07](notebooks/m07_ensembles_and_case_level.ipynb) |
| **M08** | **Aggregates I: rows to entities and windows** | group profiles for collective anomalies; group vs case vs hybrid; window length; group size as nuisance and as signal | payments | [m08](notebooks/m08_aggregates_rows_to_entities.ipynb) |
| **M09** | **Aggregates II: time series of aggregates** | forecast then residual; robust seasonal baselines; calendar effects; Poisson vs negative binomial; EWMA and CUSUM for drift; choosing the aggregation level | payment cube, **NYC taxi (real)** | [m09](notebooks/m09_aggregates_time_series.ipynb) |
| **M10** | **Aggregates III: distributions, rates and digits** | KS / Wasserstein / MMD; joint shifts that marginals miss; Benford with MAD bands; funnel plots and empirical Bayes | merchants, ledgers, payments | [m10](notebooks/m10_aggregates_distributions_rates_digits.ipynb) |
| **M11** | **Aggregates IV: cubes and root-cause drill-down** | masking by aggregation; scanning all slices; multiple testing; Adtributor; count vs mix anomalies | payment cube | [m11](notebooks/m11_aggregates_cubes_and_drilldown.ipynb) |
| **M12** | **Aggregates V: streams, change points, drift** | level shifts as change points (PELT, BinSeg); penalty as false-alarm dial; sliding windows absorb drift; RRCF CoDisp on shingles | payment cube, **NYC taxi (real)** | [m12](notebooks/m12_aggregates_streams_changepoints_drift.ipynb) |

## How to take it

```bash
# once: environment (see top-level README) and the payments data (already in data/payments.csv.gz)
.venv/bin/jupyter lab course/notebooks/            # read and run the lessons in order

# quizzes: inside each notebook (last cells), or in a terminal
.venv/bin/python -m course.quiz                    # list modules
.venv/bin/python -m course.quiz M09                # interactive 5-question quiz
.venv/bin/python -m course.quiz --all              # all 60 questions

make course                                        # rebuild + execute all notebooks (~5 min)
make test                                          # library and quiz-bank tests
```

In a notebook:

```python
from course import quiz
quiz.show("M02")
quiz.check("M02", {1: 10.24, 2: 0.5, 3: "c", 4: 8, 5: "b"})
quiz.reveal("M02")
```

## The library

| module | contents |
|---|---|
| `iforest.py` | iForest and Extended IF from scratch: `c(n)`, trees, path lengths, scores, 2-D split drawing |
| `baselines.py` | ECOD (paper's Algorithm 1), robust z (median/MAD), robust Mahalanobis |
| `metrics.py` | AP, ROC-AUC, R-precision, recall/precision at a budget, event recall, Bayes precision |
| `explain.py` | counterfactual attribution, DIFFI-style path attribution, leave-one-feature-out |
| `fusion.py` | rank normalisation, mean-rank / max-rank fusion, case scores, top-k case alerting |
| `timeseries.py` | robust seasonal decomposition, EWMA chart, two-sided CUSUM, Poisson and negative-binomial tails, shingles |
| `changepoint.py` | PELT and binary segmentation (Gaussian mean cost), BIC penalty |
| `streaming.py` | Robust Random Cut Forest (batch construction, CoDisp), sliding-window scoring |
| `aggregates.py` | group profiles, MMD (+ permutation test), KS/Wasserstein tables, Benford test, funnel limits, beta-binomial empirical Bayes, Adtributor, cube scan |
| `datasets.py` | 2-D toys, payments loader (+ cached features), payment cube generator with 7 planted aggregate anomalies, merchant rates, ledgers, NYC taxi, breast cancer |
| `quiz.py`, `questions.py` | quiz engine and the 60-question bank. Numeric answers are computed by the library, so the key cannot drift from the code |
| `viz.py` | shared plotting style: fixed, colour-blind-checked categorical order (normal = blue, anomaly = orange) |

Notebooks are generated from `scripts/course_cells/mXX.py` by `scripts/build_course.py`. Edit the
cell files, not the `.ipynb`.

## Data

* **Synthetic payments**: the whitepaper's ledger (`data/payments.csv.gz`, seed 7).
* **Synthetic payment cube**: `make_cube()` gives 210 days × 10 corridors × 4 channels × 3
  segments. It has a weekly cycle, growth, month-ends, holidays and overdispersed counts, plus a
  spike, an outage, a masked leaf, a level shift, a drift, a mix shift and a holiday trap.
* **NYC taxi demand** (real): Numenta Anomaly Benchmark, MIT licence, 5 labelled events
  (see [`data/README.md`](data/README.md)).
* **Wisconsin breast cancer** (real): bundled with scikit-learn, ODDS-style outlier protocol.

## Findings worth remembering

Several lessons came out differently from the textbook version, and the notebooks say so:

* Rolling-window row features *are* aggregation. Group profiles add little on top of them, but
  recover the collective families when the row model lacks them (M08).
* Group size is both nuisance and signal. Stratifying by size removed the size effect and killed
  velocity-burst recall. Normalising by the customer's own history kept it (M08).
* On the NYC taxi data, neither 30-minute nor daily aggregation wins on every event, and several
  "false alarms" are real holidays that the benchmark does not label (M09, M12).
* Leaked features raised AP from 0.70 to 0.80 even though neither leaked column beat its causal
  twin on its own (M05).
* Deep IF, the most sophisticated model, was the worst on the small real dataset (M04).
