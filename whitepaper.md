---
title: "Isolation-Based Anomaly Detection for International Payments"
subtitle: "A review of the isolation-forest family and the 2026 state of the art, with an open benchmark on synthetic cross-border payments"
date: "November 2026"
abstract: |
  Cross-border payment monitoring has to find fraud, money-laundering typologies and operational errors in high-volume streams where labels are scarce, delayed and biased. Isolation forests are the most widely deployed unsupervised detectors for this setting because they are fast, need few assumptions and handle contaminated training data. We review the isolation-forest family, from the original iForest (2008) through Extended, SCiForest, Fair-Cut, density-scored and Deep Isolation Forests to 2026 work on feature-sensitive isolation. We also place it in the wider 2024–2026 landscape of tabular anomaly detection, including zero-shot foundation models and LLM-based detectors. We release a synthetic generator of international payments with seven labelled anomaly families, a causal (point-in-time) feature pipeline and a reproducible benchmark. Four findings stand out. (i) Feature representation dominates algorithm choice: average precision (AP) rises from 0.02 on raw columns to 0.70 on behavioural features. (ii) Oblique and density-scored variants beat classic iForest (AP 0.71–0.74 vs 0.70) at sub-second cost. (iii) The detectors' failure modes are complementary: max-rank fusion of Extended and Deep IF with case-level alerting raises macro event recall from 0.61 to 0.84 for the same analyst workload. (iv) Single-axis, moderate-magnitude anomalies such as amount spikes remain hard for random-axis isolation, which motivates feature-sensitive variants and hybrid rule/ML designs.
---

# 1. Introduction

International payments combine three features that make anomaly detection both important and hard:

* **Many dimensions of context.** The same USD 9,500 transfer can be routine for a mid-sized importer and alarming for a student. Corridor, currency, time zone, counterparty history, device and channel all change what counts as "normal".
* **Scarce, biased labels.** Confirmed fraud and suspicious-activity outcomes arrive weeks or months late. They exist only for cases that were already alerted, and they reflect the existing rule set's blind spots.
* **Adversarial drift.** Typologies such as structuring, mule fan-out and account takeover adapt to controls.

Unsupervised detectors are therefore the default first line of defence. Among them, **Isolation Forest** (iForest) [1] has become the industry workhorse. It runs in linear time, has almost no distributional assumptions, works with sub-samples of a few hundred points, and tolerates anomalies in its own training data.

This paper has three goals:

1. Review the isolation-forest family and its 2023–2026 extensions, and place them in the current tabular anomaly-detection landscape (§2–3).
2. Provide an **open, reproducible benchmark**: a synthetic international-payments generator with seven labelled anomaly families, causal behavioural features, and an evaluation protocol aligned with how payment-monitoring teams work: alert budgets and case-level investigation (§4–5).
3. Report **empirical findings and deployment guidance**: which variant to use, how to combine variants, and where isolation-based detection falls short (§6–8).

All code is in the accompanying repository: `src/payments_gen.py`, `src/features.py` and `notebooks/isolation_forest_payments.ipynb`.

# 2. Background: the isolation principle

Most outlier detectors model normality (density, distance, reconstruction) and flag poorly modelled points. iForest inverts this: **anomalies are "few and different", so random partitioning isolates them in fewer steps**.

**Isolation tree.** Given a sub-sample of size $\psi$, recursively choose a random feature $q$ and a split value $p$ uniformly between the minimum and maximum of $q$ in the current node. Stop when a node contains one point or a depth limit $\lceil \log_2 \psi \rceil$ is reached. The path length $h(x)$ is the number of edges from the root to the leaf containing $x$, plus a correction term $c(\cdot)$ for unresolved leaves.

**Score.** With $t$ trees, the anomaly score is

$$ s(x,\psi) = 2^{-\,\mathbb{E}[h(x)]/c(\psi)}, \qquad c(n) = 2H(n-1) - \frac{2(n-1)}{n},\quad H(i)\approx \ln i + 0.5772, $$

where $c(n)$ is the average path length of an unsuccessful binary-search-tree lookup. Scores near 1 indicate anomalies; scores well below 0.5 indicate normal points.

**Why sub-sampling matters.** Small $\psi$ (the default is 256) reduces **swamping**, where normal points near anomalies get flagged, and **masking**, where clustered anomalies hide one another. Both are central to payments, where a velocity burst or structuring episode forms a dense micro-cluster. Training costs $O(t\,\psi \log \psi)$ and is independent of $n$; scoring costs $O(n\,t \log \psi)$.

**Known limitations** of the original algorithm:

* Axis-parallel cuts create score artefacts ("ghost" regions) along coordinate directions.
* Random splits ignore where the data are actually separable, which hurts clustered or local anomalies.
* Each split uses one feature, so an anomaly that differs only moderately on one of $d$ features is isolated on that feature in only about $1/d$ of splits.
* There is no native explanation of *why* a point is anomalous.

The variants below address these points.

# 3. State of the art (as of November 2026)

## 3.1 The isolation-forest family

| Year | Variant | Key idea | Addresses |
|-------|--------------|------------------------------------|----------------|
| 2008/12 | **iForest** [1] | random axis-parallel splits on sub-samples | the baseline |
| 2010 | **SCiForest** [2] | random oblique hyperplanes; split chosen from several candidates to maximise a dispersion gain | clustered anomalies |
| 2016 | **Robust Random Cut Forest** [3] | splits chosen with probability proportional to feature range; supports streaming insert/delete | streaming, irrelevant dimensions |
| 2019 | **Extended IF (EIF)** [4] | random-slope hyperplanes ($\textit{ndim}>1$) | axis-parallel artefacts |
| 2020 | **DIFFI** [5] | depth-based global and local feature importance | explainability |
| 2021 | **Fair-Cut Forest; density scoring** [6] | split by pooled-gain criterion; leaf-density instead of depth scoring | split quality, score resolution |
| 2023 | **Deep Isolation Forest (DIF)** [7] | isolation on an ensemble of *random* neural representations | non-linear, high-dimensional structure |
| 2023/24 | **ExIFFI / EIF+** [8] | explanations for EIF; hyperplane sampling that generalises better | explainability, generalisation |
| 2026 | **Anisotropic IF (AIF)** [9] | EIF with controllable sensitivity per feature or direction | domain-weighted sensitivity |
| 2026 | RiForest [10], RIFT [11] | robust split selection via soft sparse random projection; deterministic, MST-based "relative isolation" | stability across seeds and noisy variables |

Three trends stand out. First, **split selection** has moved from purely random to *guided* splits (SCiForest, Fair-Cut, RiForest), at some risk of over-specialising, as our results show. Second, **representation learning** has entered through Deep IF, which keeps isolation's efficiency while borrowing the expressiveness of neural networks. Third, **controllability and explainability** have become first-class goals (DIFFI, ExIFFI, AIF). Regulated deployments, where each alert needs a reason, drive this trend. RiForest and RIFT are very recent. We report their claims as stated by the authors and have not reproduced them.

## 3.2 Beyond isolation: the wider tabular anomaly-detection landscape

* **Parameter-free statistical detectors.** ECOD [12] scores points by empirical-CDF tail probabilities per dimension. It is deterministic, fast and interpretable, and is a strong baseline that we include.
* **Benchmarks.** ADBench [13] compared 30 algorithms on 57 datasets. It found that no unsupervised method is statistically dominant, that iForest is consistently among the most robust choices, and that **even a few labels** (semi-supervised detection) can beat purely unsupervised methods. These conclusions shape our deployment advice (§7).
* **Deep generative and self-supervised detectors**, such as diffusion-based [14] and masked-cell-modelling [15] approaches, report gains on tabular benchmarks, but at much higher cost and tuning effort.
* **Foundation models and zero-shot detection.** The main 2024–2026 development is the move from fitting a detector per dataset toward pre-trained models that do detection *in context*. FoMo-0D [16] is a prior-data-fitted transformer trained on synthetic data that detects outliers on a new table with no training and no model selection. LLM-based detectors serialise rows into text and perform zero-shot, batch-level detection [17]. ReTabAD [18] (ICLR 2026) shows that supplying the *semantic context* of columns, which classical detectors discard, improves zero-shot LLM detection by +7.6% AUROC on average. PyOD 2 [19] uses an LLM to *select* among 45 classical and deep detectors.
* **Graph-based detection.** Payments form a network, and typologies such as mule rings, round-tripping and layering chains are relational. Graph neural networks for fraud and AML, together with realistic synthetic AML transaction graphs [20], form a separate line of work. Tabular isolation methods only reach it through hand-built graph features.

**Practical reading for 2026:** isolation forests remain the best cost/robustness trade-off for a first-line unsupervised score on engineered behavioural features. Foundation-model detectors are promising for cold-start (new corridors, new products) but are not yet proven at payment-stream volumes or under model-risk governance. Graph methods are complementary rather than competing.

# 4. A synthetic international-payments benchmark

## 4.1 Generator

`src/payments_gen.py` simulates **5,000 customers** in three segments over **120 days**:

| Segment | Share | Median amount (USD) | Payments/month | Channels |
|---|---|---|---|---|
| retail | 70% | 300 | 3 | mobile, web, card |
| SME | 25% | 3,000 | 8 | web, SWIFT, API |
| corporate | 5% | 40,000 | 20 | SWIFT, API |

Each customer has a home country (18 sending countries, 16 currencies with time-zone offsets), 1–3 preferred destination corridors, a fixed set of beneficiaries with Dirichlet-distributed usage weights, preferred local active hours, 1–2 devices, and log-normal amounts around a customer-specific median. The payment currency is the sender's (70%), the receiver's (20%), USD (10%), or occasionally (0.5%) an unrelated third currency, which represents benign third-currency invoicing. The applied FX rate carries ±0.3% spread noise. The first **30 days are a burn-in**: they supply clean history for features and are not scored. The scored window has **87,781 payments**.

## 4.2 Anomaly taxonomy

Anomalies are injected only into the 90-day evaluation window, as **65 events per family** (454 events, 1,701 rows, 1.94% of rows). The families cover the three classical anomaly types (point, contextual, collective) and map to recognised fraud/AML typologies:

| Family | Type | Mechanism | Real-world analogue |
|--------------|----------|----------------------------|------------------------|
| amount_spike | point | amount × U(8, 40) of customer norm | fat-finger error, first-party fraud |
| structuring | collective | 4–8 payments of USD 8.5–9.95k within 48h, partly new beneficiaries | evading the USD 10k reporting threshold ("smurfing") |
| high_risk_corridor | contextual | new beneficiary in a high-risk jurisdiction (toy list) | sanctions/AML exposure |
| account_takeover | contextual + point | new device, 01–05 local time, new country, 3–10× amount | credential compromise, APP fraud |
| velocity_burst | collective | 10–20 payments in ~1h to new beneficiaries | mule fan-out, card testing |
| fx_manipulation | point | applied rate off market by 4–15% | rate manipulation, insider abuse |
| currency_mismatch | contextual | payment in a currency unrelated to either party | layering signal |

![Overview of the synthetic data: amount distributions by segment, corridor structure, local-time profile and anomalous rows per family.](figures/fig1_data_overview.png){width=100%}

## 4.3 Causal behavioural features

Detectors see **15 features** (`src/features.py`). Every one is computed **point-in-time**: from the current payment plus the *same customer's strictly earlier* payments. A real-time scorer can therefore compute them, and there is no look-ahead leakage.

* **Magnitude:** `log_amount_usd`, and `amount_z_cust`, the z-score of log-amount against the customer's prior history, shrunk toward segment statistics when the history is short.
* **Timing:** `hour_dev_cust`, the circular distance from the customer's usual local hour, and `is_night_local`.
* **Novelty:** `new_beneficiary`, `new_country`, `new_device`.
* **Risk and pricing:** `receiver_risk`, `fx_deviation` = |applied/market − 1|, `currency_mismatch`.
* **Velocity (trailing windows):** `txn_count_1h`, `txn_count_24h`, `log_sum_usd_24h`, `distinct_benef_24h`, and `near_threshold_48h`, the count of payments between USD 8k and 10k.

![Feature signatures of each family (mean, in standard units relative to normal traffic). Each family has a distinct signature, but most are carried by only 2–4 of the 15 features.](figures/fig2_feature_signatures.png){width=100%}

# 5. Experimental protocol

* **Unsupervised and transductive.** Each detector is fit on the evaluation window itself, which is contaminated by the anomalies we want to find, and then scores it. This mirrors a periodic batch refit on recent traffic. Labels are used only for evaluation.
* **Detectors.**
  * iForest: scikit-learn, $t=300$, $\psi=256$.
  * Extended IF: isotree, $\textit{ndim}=3$.
  * SCiForest: isotree, $\textit{ndim}=2$, 10 candidate splits, average-gain criterion.
  * Fair-Cut Forest: isotree, $\psi=32$, pooled gain.
  * Density-scored IF: isotree.
  * Deep IF: PyOD, 50 random representations × 6 trees.
  * ECOD: PyOD.
* **Metrics.** ROC-AUC, average precision (AP), R-precision, and precision/recall at a **2% alert budget**: 1,756 alerts, roughly the volume an investigations team reviews. Recall is reported at **row** and **event** level; an event such as a 6-payment structuring episode counts as detected if any of its payments is alerted.
* **Variance.** Three model seeds per stochastic detector (mean ± sd). The data seed is fixed. Seed-to-seed variance is small next to the gaps we discuss, except where noted.

# 6. Results

## 6.1 Overall detection

| Model | ROC-AUC | AP | Precision @2% | Recall @2% | Fit+score (s) |
|---|---|---|---|---|---|
| iForest | 0.976 ± .001 | 0.698 ± .023 | 0.617 | 0.637 | 2.6 |
| Extended IF | **0.982** ± .000 | 0.737 ± .001 | 0.652 | 0.673 | 0.9 |
| SCiForest | 0.963 ± .000 | 0.371 ± .001 | 0.413 | 0.426 | 1.1 |
| Fair-Cut Forest | 0.950 ± .000 | 0.714 ± .000 | **0.667** | **0.688** | 0.5 |
| IF (density score) | 0.972 ± .000 | **0.743** ± .000 | 0.639 | 0.660 | 0.4 |
| Deep IF | 0.957 ± .001 | 0.279 ± .030 | 0.253 | 0.261 | 227 |
| ECOD | 0.971 | 0.646 | 0.620 | 0.640 | 1.0 |

*87,781 payments, 15 features, 8-core CPU.*

All detectors exceed 0.95 ROC-AUC, which is the usual reason ROC-AUC misleads at 2% prevalence. **AP and budgeted precision separate them clearly.** Extended IF, density-scored IF and Fair-Cut Forest improve on classic iForest by 2–5 AP points, with an **order of magnitude lower seed-to-seed variance** (AP sd ≤ 0.001 vs 0.023). The low-false-positive regime matters most for high-severity queues, and here density scoring is clearly best: it recovers roughly 40% of anomalies at FPR = $10^{-4}$, against about 17% for classic iForest (Figure 3).

![ROC (log-FPR) and precision-recall curves, seed 0. The dotted line is prevalence.](figures/fig3_roc_pr.png){width=100%}

## 6.2 What each detector catches

![Row- and event-level recall per family at the 2% budget.](figures/fig4_recall_by_type.png){width=100%}

The per-family view (Figure 4) shows more than the aggregate metrics:

* **Account takeover, velocity bursts and structuring** are caught at ≥95% event recall by every forest. Their signatures span several extreme features at once (Figure 2), which is exactly what isolation exploits.
* **SCiForest over-specialises.** Gain-guided hyperplanes lock onto the most separable direction, `receiver_risk`, and find 100% of high-risk-corridor events, but they starve other families. Guided splitting trades breadth for depth.
* **Deep IF is complementary, not inferior.** It is weak overall on these low-dimensional, partly binary features, consistent with its design target of high-dimensional, non-linear data. Yet it is the *only* detector that catches currency-mismatch (100%) and FX-manipulation (94%) anomalies. Its random non-linear projections amplify rare binary/continuous interactions that axis-parallel and low-$\textit{ndim}$ splits seldom isolate.
* **Amount spikes are the hard case (≤5% recall).** This is counter-intuitive, since an 8–40× amount is the textbook anomaly. Two effects combine:
  1. The spike lives on **one axis out of 15**, so random-feature isolation spends few splits on it.
  2. Per-customer z-scores from short histories have **heavy tails**: 737 normal payments (0.86%) exceed $z=3$, while the median spike reaches only $z=3.4$.

  This is the *dilution* problem that feature-sensitive isolation (AIF [9]) is designed to fix. In practice it calls for a dedicated univariate guard, e.g. a Bayesian-shrunk amount z-score rule.

![iForest score distributions per family against the 2% alert threshold.](figures/fig5_score_distributions.png){width=100%}

## 6.3 Ablations

![(a) Raw columns vs causal features, and transductive vs clean-reference training. (b) Leave-one-feature-out AP change for iForest.](figures/fig6_ablations.png){width=100%}

* **Representation dominates.** iForest on raw columns (amount, UTC hour, receiver risk) reaches AP **0.022**, barely above prevalence. On causal features it reaches **0.698**. No choice of algorithm comes close to this effect.
* **Contamination is benign.** Fitting on the clean burn-in and scoring the evaluation window gives AP 0.674 ± 0.020, compared with 0.698 ± 0.019 for transductive fitting. Sub-sampling makes iForest robust to the 2% contamination, so a clean reference set is not required.
* **Velocity features carry the most signal** (`txn_count_1h`, `txn_count_24h`, `distinct_benef_24h`).
* **Novelty flags can hurt.** Removing `new_device` or `new_country` *raises* AP by 0.06–0.07. With a 30-day history, the first use of a customer's second phone, or a rarely used corridor, is a benign novelty. To an isolation tree such a binary flag is as isolating as a fraud signal. These two features are the top attribution for 75% of false positives (§6.5).

## 6.4 Hyper-parameter sensitivity

![iForest AP over sub-sample size ψ and number of trees t (mean of three seeds).](figures/fig7_hyperparams.png){width=85%}

AP varies between 0.61 and 0.71 across a 256-fold range of $\psi$, which makes iForest notably forgiving. Three observations:

1. **More trees matter more than $\psi$**: 300 trees beat 25–100 at almost every $\psi$, mostly by reducing variance.
2. Small-to-moderate sub-samples ($\psi=64$–$512$) are best, as the original paper recommends.
3. Very large $\psi$ (8192) degrades AP, because masking returns once the dense velocity-burst clusters are fully represented in each tree's sample.

## 6.5 Explaining alerts

Each alert is explained with a **counterfactual-ablation attribution**: replace feature $j$ by its median over normal-looking traffic, re-score, and record the score drop. This needs one forest pass per feature and is faithful to the fitted model. Path-based methods (DIFFI [5], ExIFFI [8]) are cheaper at scale and give comparable rankings.

![Mean attribution share among alerts by family. Explanations recover each family's mechanism: near-threshold count for structuring, velocity for bursts, FX deviation for FX manipulation, novelty plus night-time for account takeover.](figures/fig8_explanations.png){width=100%}

The explanations recover the generating mechanism of every family without supervision, which is what an analyst needs to triage an alert. They also *diagnose* the detector. False positives are dominated by `new_device` and `new_country`, which are the top attribution for 401 and 109 of 679 false positives respectively. That is the same conclusion the leave-one-feature-out ablation reached independently.

![PCA of the 15-dimensional feature space. Velocity bursts form the long arm; most other families sit at the edge of the normal mass, where isolation separates them on low-variance directions that PCA under-represents.](figures/fig9_pca.png){width=100%}

## 6.6 Fusion and case-level alerting

Since the detectors fail differently, we test three cheap remedies at an **identical workload of 1,756 alerts**:

1. **Pruning** `new_device` and `new_country`.
2. **Rank fusion**, either mean-rank or max-rank, where max-rank is an "OR" of detectors.
3. **Case-level alerting**: aggregate scores to (customer, day) with max, and alert on the top 1,756 cases instead of rows.

| Configuration | AP (rows) | Event recall, row alerts | Event recall, case alerts |
|---|---|---|---|
| Extended IF | 0.736 | 0.613 | 0.721 |
| Extended IF (pruned) | **0.804** | 0.567 | 0.613 |
| Mean-rank EIF + DIF + ECOD (pruned) | 0.791 | 0.662 | 0.777 |
| Max-rank EIF + DIF (pruned) | 0.598 | **0.699** | **0.842** |

*Event recall is macro-averaged over the seven families.*

![Event-level recall per family, row vs case-level alerting, at the same workload.](figures/fig10_fusion_case_level.png){width=100%}

Three lessons:

* **Case-level alerting is free recall.** A 15-payment burst no longer uses 15 alert slots, and the freed capacity reaches single-payment anomalies: high-risk-corridor recall rises from 0.48 to 1.00 for Extended IF.
* **Max-rank fusion recovers Deep IF's niche** (currency-mismatch event recall from 0.05 for Extended IF to 1.00) without losing the forest's coverage. Combined with case-level alerting, it lifts macro event recall from **0.61 to 0.84**.
* **AP and coverage can disagree.** The pruned model has the best AP but drops high-risk-corridor recall to 0.06–0.20, because `new_country` was what isolated those events. In a compliance setting, *per-typology coverage* should be a primary acceptance criterion alongside AP.

# 7. Deployment guidance

1. **Invest in features before algorithms.** Build a point-in-time feature store of per-customer baselines, trailing velocity windows and counterparty novelty. This is where most of the detection power comes from (§6.3).
2. **Default model:** Extended IF or density-scored IF (isotree) with $t \geq 300$, $\psi \in [128, 512]$, refit on a sliding 60–90-day window. Both are sub-second at this scale and stable across seeds.
3. **Add Deep IF as a complementary detector,** fused by max-rank. It runs as a slower batch job (minutes) for rare-combination anomalies.
4. **Alert on cases, not rows.** Aggregate to customer-day (or customer-counterparty-week), and set thresholds per segment as score percentiles to meet a fixed review budget.
5. **Treat binary novelty flags with care.** Down-weight them, condition them on history length, or encode them as rarity-weighted values such as "days since device first seen" rather than raw 0/1 flags.
6. **Keep rules where rules belong.** Sanctions screening and statutory thresholds are deterministic obligations, not anomaly-detection problems. Single-axis checks such as amount spikes against a robust baseline are better served by explicit guard rules (§6.2).
7. **Close the loop.** Feed analyst dispositions back. ADBench [13] shows that even a few labels make semi-supervised detectors beat unsupervised ones. Once labels accumulate, a supervised gradient-boosted model on the same features, *stacked with* the isolation score as a feature, is the standard next step.
8. **Explain every alert.** Attach the top-3 attributions (§6.5) to each case. This speeds triage, supports model-risk governance (documentation, ongoing monitoring, outcome analysis), and exposes feature defects such as the novelty-flag false positives found here.
9. **Monitor drift.** Track population-stability metrics on features and the alert rate per segment and corridor. Re-validate with above- and below-the-line testing when they move.
10. **Watch the frontier.** Zero-shot tabular foundation models [16] and context-aware LLM detectors [18] are the most promising options for cold-start corridors and products. Feature-sensitive isolation [9] directly targets the dilution failure mode identified here.

# 8. Limitations

* **Synthetic data.** The generator encodes our assumptions. Real traffic has seasonality, holidays, correlated customers, payroll cycles and merchant behaviour that we do not model, and real anomalies are not injected independently of normal behaviour.
* **No relational typologies.** Round-tripping, mule networks and layering chains need graph features or graph models and are out of scope.
* **No adversary.** Injected anomalies do not adapt to the detector.
* **Single data seed.** Model-seed variance is reported, but data-seed variance is not. Small differences, such as Extended IF vs density IF, should not be over-interpreted.
* **Transductive evaluation** matches batch refits but not strictly online scoring. Streaming variants (RRCF [3], half-space trees) are the appropriate tools there.

# 9. Conclusion

Isolation forests remain, in 2026, the most practical first-line unsupervised detector for payment monitoring. The variants of the last few years (oblique, density-scored and deep) offer measurable gains and, more importantly, *different* failure modes. The largest improvements in our benchmark do not come from a new algorithm, however. They come from **causal behavioural features** (0.02 to 0.70 AP), **case-level alerting** and **rank fusion of complementary detectors** (0.61 to 0.84 event recall at fixed workload). Single-axis anomalies remain the clearest open weakness of random isolation. They are the natural target for the feature-sensitive and foundation-model approaches now emerging.

# References

[1] F. T. Liu, K. M. Ting, Z.-H. Zhou. *Isolation Forest.* ICDM 2008; *Isolation-Based Anomaly Detection*, ACM TKDD 6(1), 2012.

[2] F. T. Liu, K. M. Ting, Z.-H. Zhou. *On Detecting Clustered Anomalies Using SCiForest.* ECML-PKDD 2010.

[3] S. Guha, N. Mishra, G. Roy, O. Schrijvers. *Robust Random Cut Forest Based Anomaly Detection on Streams.* ICML 2016.

[4] S. Hariri, M. Carrasco Kind, R. J. Brunner. *Extended Isolation Forest.* IEEE TKDE. arXiv:1811.02141, 2018.

[5] M. Carletti, M. Terzi, G. A. Susto. *Interpretable Anomaly Detection with DIFFI: Depth-based Isolation Forest Feature Importance.* arXiv:2007.11117, 2020.

[6] D. Cortes. *Revisiting Randomized Choices in Isolation Forests.* arXiv:2110.13402, 2021.

[7] H. Xu, G. Pang, Y. Wang, Y. Wang. *Deep Isolation Forest for Anomaly Detection.* IEEE TKDE 2023. arXiv:2206.06602.

[8] A. Arcudi, D. Frizzo, C. Masiero, G. A. Susto. *Enhancing Interpretability and Generalizability in Extended Isolation Forests (ExIFFI, EIF+).* arXiv:2310.05468.

[9] I. Donhauzer. *Extended Isolation Forest with Feature Sensitivities (Anisotropic Isolation Forest).* arXiv:2602.09704, 2026.

[10] *Robust Isolation Forest using Soft Sparse Random Projection (RiForest).* International Journal of Machine Learning and Cybernetics, 2026.

[11] M. D. Szalai, G. Horváth. *RIFT: Relative Isolation From Trees for Anomaly Detection.* arXiv:2610.12244, 2026.

[12] Z. Li, Y. Zhao, X. Hu, N. Botta, C. Ionescu, G. H. Chen. *ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions.* IEEE TKDE 2022. arXiv:2201.00382.

[13] S. Han, X. Hu, H. Huang, M. Jiang, Y. Zhao. *ADBench: Anomaly Detection Benchmark.* NeurIPS 2022. arXiv:2206.09426.

[14] V. Livernoche et al. *On Diffusion Modeling for Anomaly Detection.* ICLR 2024. arXiv:2305.18593.

[15] J. Yin et al. *MCM: Masked Cell Modeling for Anomaly Detection in Tabular Data.* ICLR 2024.

[16] Y. Shen, H. Wen, L. Akoglu. *FoMo-0D: A Foundation Model for Zero-shot Tabular Outlier Detection.* TMLR 2025. arXiv:2409.05672.

[17] A. Li, Y. Zhao, C. Qiu, M. Kloft, P. Smyth, M. Rudolph, S. Mandt. *Anomaly Detection of Tabular Data Using LLMs.* arXiv:2406.16308, 2024.

[18] S. Yoon, D. Kim, S. Yoon, Y. S. Sim, S. Yoa, et al. *ReTabAD: A Benchmark for Restoring Semantic Context in Tabular Anomaly Detection.* ICLR 2026. arXiv:2510.02060.

[19] S. Chen, Z. Qian, W. Siu, X. Hu, J. Li, S. Li, et al. *PyOD 2: A Python Library for Outlier Detection with LLM-powered Model Selection.* arXiv:2412.12154, 2024.

[20] E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel, K. Atasu. *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.* NeurIPS 2023 (Datasets & Benchmarks). arXiv:2306.16424.
