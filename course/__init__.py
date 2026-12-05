"""Anomaly detection course: from isolation forests to aggregate-level monitoring.

Sub-modules (all pure numpy/pandas/scipy, written for readability):

* ``iforest``     - Isolation Forest and Extended IF from scratch
* ``baselines``   - ECOD from scratch, robust z-scores, Mahalanobis
* ``metrics``     - AP, recall at an alert budget, event-level recall
* ``explain``     - counterfactual attributions, path-based (DIFFI-style) attributions
* ``fusion``      - rank fusion and case-level alerting
* ``timeseries``  - seasonal baselines, EWMA and CUSUM charts, count models
* ``changepoint`` - PELT and binary segmentation for mean shifts
* ``streaming``   - Robust Random Cut Forest (batch), sliding-window detectors
* ``aggregates``  - group/distribution anomalies, Benford, funnel plots,
                    empirical Bayes, cube drill-down (Adtributor)
* ``datasets``    - toy data, payments data, aggregate cube generator, NYC taxi
* ``quiz``        - five questions per module, checked in notebooks or on the CLI
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURSE_DIR = Path(__file__).resolve().parent
