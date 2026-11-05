# Reference papers

Run `scripts/download_papers.sh` to fetch the open-access arXiv PDFs into `papers/pdf/`. The PDFs are not committed, out of respect for the authors' licences. The titles below were checked against the downloaded PDFs on 2026-11-04.

## Isolation-forest family

| Year | Method | Paper | Link | Implementation used |
|---|---|---|---|---|
| 2008 | **iForest** | Liu, Ting & Zhou, *Isolation Forest*, ICDM 2008; extended in ACM TKDD 2012 | [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17) | `sklearn.ensemble.IsolationForest` |
| 2010 | **SCiForest** | Liu, Ting & Zhou, *On Detecting Clustered Anomalies Using SCiForest*, ECML-PKDD 2010 | [doi:10.1007/978-3-642-15883-4_18](https://doi.org/10.1007/978-3-642-15883-4_18) | `isotree` (gain-guided oblique splits) |
| 2019 | **Extended IF** | Hariri, Carrasco Kind & Brunner, *Extended Isolation Forest*, IEEE TKDE | [arXiv:1811.02141](https://arxiv.org/abs/1811.02141) | `isotree` (`ndim>1`) |
| 2020 | **DIFFI** (explanations) | Carletti, Terzi & Susto, *Interpretable Anomaly Detection with DIFFI* | [arXiv:2007.11117](https://arxiv.org/abs/2007.11117) | discussed |
| 2021 | **Fair-Cut Forest / density scoring** | Cortes, *Revisiting randomized choices in isolation forests* | [arXiv:2110.13402](https://arxiv.org/abs/2110.13402) | `isotree` |
| 2023 | **Deep Isolation Forest** | Xu, Pang, Wang & Li, *Deep Isolation Forest for Anomaly Detection*, IEEE TKDE | [arXiv:2206.06602](https://arxiv.org/abs/2206.06602) | `pyod.models.dif.DIF` |
| 2023 | **ExIFFI / EIF+** | Arcudi, Frizzo, Masiero & Susto, *Enhancing Interpretability and Generalizability in Extended Isolation Forests* | [arXiv:2310.05468](https://arxiv.org/abs/2310.05468) | discussed |
| 2026 | **Anisotropic IF (AIF)** | Donhauzer, *Extended Isolation Forest with feature sensitivities* | [arXiv:2602.09704](https://arxiv.org/abs/2602.09704) | discussed |

## Wider state of the art (tabular anomaly detection)

| Year | Topic | Paper | Link |
|---|---|---|---|
| 2022 | Parameter-free baseline | Li et al., *ECOD: Unsupervised Outlier Detection Using Empirical CDFs*, IEEE TKDE | [arXiv:2201.00382](https://arxiv.org/abs/2201.00382) |
| 2022 | Benchmark | Han et al., *ADBench: Anomaly Detection Benchmark*, NeurIPS | [arXiv:2206.09426](https://arxiv.org/abs/2206.09426) |
| 2024 | LLMs as zero-shot detectors | Li et al., *Anomaly Detection of Tabular Data Using LLMs* | [arXiv:2406.16308](https://arxiv.org/abs/2406.16308) |
| 2024/25 | Foundation model, zero-shot | Shen, Wen & Akoglu, *FoMo-0D: A Foundation Model for Zero-shot Tabular Outlier Detection*, TMLR 2025 | [arXiv:2409.05672](https://arxiv.org/abs/2409.05672) |
| 2024 | Library + LLM model selection | Chen et al., *PyOD 2: A Python Library for Outlier Detection with LLM-powered Model Selection* | [arXiv:2412.12154](https://arxiv.org/abs/2412.12154) |
| 2025/26 | Semantic-context benchmark | Yoon et al., *ReTabAD: A Benchmark for Restoring Semantic Context in Tabular Anomaly Detection*, ICLR 2026 | [arXiv:2510.02060](https://arxiv.org/abs/2510.02060) |

Other recent isolation-forest work mentioned in the whitepaper but not downloaded: RiForest (robust iForest with soft sparse random projection, *IJMLC* 2026) and RIFT (*Relative Isolation From Trees*, arXiv:2610.12244). Their details come from listings only and have not been independently checked.
