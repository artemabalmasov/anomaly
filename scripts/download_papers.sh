#!/usr/bin/env bash
# Download the reference papers (open-access arXiv versions) into papers/pdf/.
# The PDFs are also committed under papers/pdf/; this script re-fetches any that are missing.
set -euo pipefail
cd "$(dirname "$0")/../papers"
mkdir -p pdf
while IFS='|' read -r file url; do
  [[ -z "$file" || "$file" == \#* ]] && continue
  if [[ -s "pdf/$file" ]]; then echo "skip  $file"; continue; fi
  echo "fetch $file"
  curl -fsSL -A "anomaly-papers-fetcher" -o "pdf/$file" "$url" || echo "  FAILED: $url"
done <<'EOF'
# --- isolation-forest family ---
2008_liu_isolation_forest.pdf|https://www.lamda.nju.edu.cn/publication/icdm08b.pdf
2012_liu_isolation_based_anomaly_detection_tkdd.pdf|https://www.lamda.nju.edu.cn/publication/tkdd11.pdf
2016_guha_robust_random_cut_forest.pdf|https://proceedings.mlr.press/v48/guha16.pdf
2019_hariri_extended_isolation_forest.pdf|https://arxiv.org/pdf/1811.02141
2023_xu_deep_isolation_forest.pdf|https://arxiv.org/pdf/2206.06602
2021_cortes_revisiting_randomized_choices_iforest.pdf|https://arxiv.org/pdf/2110.13402
2020_carletti_diffi_interpretable_iforest.pdf|https://arxiv.org/pdf/2007.11117
2023_arcudi_exiffi_extended_iforest_explanations.pdf|https://arxiv.org/pdf/2310.05468
2026_eif_feature_sensitivities.pdf|https://arxiv.org/pdf/2602.09704
2026_rift_relative_isolation_from_trees.pdf|https://arxiv.org/pdf/2610.12244
# --- broader / recent anomaly detection ---
2022_li_ecod.pdf|https://arxiv.org/pdf/2201.00382
2022_han_adbench.pdf|https://arxiv.org/pdf/2206.09426
2024_shen_fomo0d_zero_shot_outlier_detection.pdf|https://arxiv.org/pdf/2409.05672
2024_li_llms_zero_shot_tabular_anomaly_detection.pdf|https://arxiv.org/pdf/2406.16308
2025_yoon_retabad_benchmark.pdf|https://arxiv.org/pdf/2510.02060
2024_chen_pyod2.pdf|https://arxiv.org/pdf/2412.12154
2024_livernoche_diffusion_anomaly_detection.pdf|https://arxiv.org/pdf/2305.18593
2023_altman_synthetic_aml_transactions.pdf|https://arxiv.org/pdf/2306.16424
EOF
ls -la pdf
