# Reference papers

The PDFs are in `papers/pdf/` (18 files). They are open-access copies from arXiv, PMLR and the authors' lab site, and each title was checked against its PDF on 2026-11-04. `scripts/download_papers.sh` re-fetches any that are missing. Copyright stays with the authors and publishers: the copies are for private research use, so check each paper's licence before making this repository public.

## Isolation-forest family

| Year | Method | Paper | Link | Implementation used |
|---|---|---|---|---|
| 2008 | **iForest** | Liu, Ting & Zhou, *Isolation Forest*, ICDM 2008; extended in ACM TKDD 2012 | [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17) · `2008_liu_*.pdf`, `2012_liu_*.pdf` | `sklearn.ensemble.IsolationForest` |
| 2010 | **SCiForest** | Liu, Ting & Zhou, *On Detecting Clustered Anomalies Using SCiForest*, ECML-PKDD 2010 | [doi:10.1007/978-3-642-15883-4_18](https://doi.org/10.1007/978-3-642-15883-4_18) (paywalled, no PDF) | `isotree` (gain-guided oblique splits) |
| 2016 | **Robust Random Cut Forest** | Guha, Mishra, Roy & Schrijvers, *Robust Random Cut Forest Based Anomaly Detection on Streams*, ICML 2016 | [PMLR v48](https://proceedings.mlr.press/v48/guha16.html) | discussed |
| 2019 | **Extended IF** | Hariri, Carrasco Kind & Brunner, *Extended Isolation Forest*, IEEE TKDE | [arXiv:1811.02141](https://arxiv.org/abs/1811.02141) | `isotree` (`ndim>1`) |
| 2020 | **DIFFI** (explanations) | Carletti, Terzi & Susto, *Interpretable Anomaly Detection with DIFFI* | [arXiv:2007.11117](https://arxiv.org/abs/2007.11117) | discussed |
| 2021 | **Fair-Cut Forest / density scoring** | Cortes, *Revisiting randomized choices in isolation forests* | [arXiv:2110.13402](https://arxiv.org/abs/2110.13402) | `isotree` |
| 2023 | **Deep Isolation Forest** | Xu, Pang, Wang & Wang, *Deep Isolation Forest for Anomaly Detection*, IEEE TKDE | [arXiv:2206.06602](https://arxiv.org/abs/2206.06602) | `pyod.models.dif.DIF` |
| 2023 | **ExIFFI / EIF+** | Arcudi, Frizzo, Masiero & Susto, *Enhancing Interpretability and Generalizability in Extended Isolation Forests* | [arXiv:2310.05468](https://arxiv.org/abs/2310.05468) | discussed |
| 2026 | **Anisotropic IF (AIF)** | Donhauzer, *Extended Isolation Forest with feature sensitivities* | [arXiv:2602.09704](https://arxiv.org/abs/2602.09704) | discussed |
| 2026 | **RIFT** | Szalai & Horváth, *RIFT: Relative Isolation From Trees For Anomaly Detection* | [arXiv:2610.12244](https://arxiv.org/abs/2610.12244) | discussed |

## Wider state of the art (tabular anomaly detection)

| Year | Topic | Paper | Link |
|---|---|---|---|
| 2022 | Parameter-free baseline | Li et al., *ECOD: Unsupervised Outlier Detection Using Empirical CDFs*, IEEE TKDE | [arXiv:2201.00382](https://arxiv.org/abs/2201.00382) |
| 2022 | Benchmark | Han et al., *ADBench: Anomaly Detection Benchmark*, NeurIPS | [arXiv:2206.09426](https://arxiv.org/abs/2206.09426) |
| 2024 | LLMs as zero-shot detectors | Li et al., *Anomaly Detection of Tabular Data Using LLMs* | [arXiv:2406.16308](https://arxiv.org/abs/2406.16308) |
| 2024/25 | Foundation model, zero-shot | Shen, Wen & Akoglu, *FoMo-0D: A Foundation Model for Zero-shot Tabular Outlier Detection*, TMLR 2025 | [arXiv:2409.05672](https://arxiv.org/abs/2409.05672) |
| 2023 | Synthetic AML data | Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 D&B | [arXiv:2306.16424](https://arxiv.org/abs/2306.16424) |
| 2024 | Diffusion-based detection | Livernoche et al., *On Diffusion Modeling for Anomaly Detection*, ICLR 2024 | [arXiv:2305.18593](https://arxiv.org/abs/2305.18593) |
| 2024 | Library + LLM model selection | Chen et al., *PyOD 2: A Python Library for Outlier Detection with LLM-powered Model Selection* | [arXiv:2412.12154](https://arxiv.org/abs/2412.12154) |
| 2025/26 | Semantic-context benchmark | Yoon et al., *ReTabAD: A Benchmark for Restoring Semantic Context in Tabular Anomaly Detection*, ICLR 2026 | [arXiv:2510.02060](https://arxiv.org/abs/2510.02060) |

Cited in the whitepaper but not downloaded, because no open-access copy was found: SCiForest (ECML-PKDD 2010), RiForest (*IJMLC* 2026; details come from its listing only) and MCM (ICLR 2024).
