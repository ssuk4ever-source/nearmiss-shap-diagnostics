# Supplementary Material S1 — Python Implementation

**Manuscript**: From Reactive Records to Proactive Indicators: An Explainable Diagnostic Framework for Lifecycle-Phase Near-Miss Risk in Construction
**Target Journal**: *Safety Science* (Elsevier)
**Author**: Joosung Lee, Department of Urban Architecture, Kangwon National University

---

## 1. Purpose

This package reproduces the analyses reported in the manuscript:

| Section | Topic | Reproducible artifact |
|---|---|---|
| 3.2 | 12-predictor engineering (leakage-safe) | `src/data_preprocessing.py` |
| 3.3 + Appendix A | KOSHA-aligned class consolidation | `configs/Y{1,2,3}_mapping.json` |
| 3.4 / Table 3 | Multi-class XGBoost CV | `cross_validate_multiclass()` |
| 3.4.3 / Table 2 | Baseline comparison (XGB/LGBM/Stack) | `compare_baselines()` |
| 3.4.4 / Table 4 | Classifier Chain vs Independent | `evaluate_classifier_chain()` |
| 3.5 / Table 7 | Binary classifier + Optuna tuning | `tune_binary_classifier()` |
| 3.6 / Table 5 | Global SHAP (organizational tier) | `compute_global_shap()` |
| 3.6.2 | Group SHAP (site tier) | `compute_group_shap()` |
| 3.6.3 | Instance SHAP (incident tier) | `explain_single_instance()` |
| 3.7 / Table 8 | 4-step reliability validation | `src/shap_analysis.py` |
| 3.7.4 / 4.8.4 | Temporal leakage validation | `four_scenario_temporal_validation()` |
| 3.8 / Table 9 | KOSHA external validation | `src/eval_robustness.py` |

---

## 2. Quick Start

### 2.1 Environment

Python 3.10+ recommended.

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate              # macOS/Linux
# venv\Scripts\activate.bat           # Windows

# Install dependencies (versions pinned for reproducibility)
pip install -r requirements.txt
```

### 2.2 Data setup

Two CSV files are required:

| File | Source | Required for |
|---|---|---|
| `data/nearmiss_records.csv` | **Restricted access** (NDA with major Korean construction firm) | Primary analysis |
| `data/KOSHA_construction_2017_2023.csv` | **Public** — KOSHA portal | Section 4.9 external validation |

The KOSHA microdata is publicly available at:
https://portal.kosha.or.kr/archive/indus-acc-statis/indus-status-data

The primary near-miss data is subject to a non-disclosure agreement and is **not redistributable**. Researchers wishing to apply this framework to their own near-miss data should structure the CSV according to `docs/DATA_SCHEMA.md` and update `configs/config.yaml` accordingly.

### 2.3 Run end-to-end

```bash
python run_analysis.py --config configs/config.yaml
```

Output artifacts (Table 2 through Table 9, plus reliability validation JSONs) are written to `outputs/`.

---

## 3. Package Structure

```
supplementary/
├── README.md                      # This file
├── requirements.txt                # Pinned dependencies
├── run_analysis.py                 # End-to-end pipeline (13 steps)
├── configs/
│   ├── config.yaml                 # Hyperparameters + data paths
│   ├── Y1_mapping.json             # 14 → 8 accident type mapping
│   ├── Y2_mapping.json             # 15 → 8 causative agent mapping
│   └── Y3_mapping.json             # 15 → 7 injured body part mapping
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py       # Section 3.2: 12-predictor engineering
│   ├── model_training.py           # Section 3.4-3.5: XGBoost + baselines + Optuna
│   ├── shap_analysis.py            # Section 3.6-3.7: 3-tier SHAP + reliability
│   └── eval_robustness.py          # Section 3.7.4 + 3.8: temporal + KOSHA validation
└── docs/
    ├── DATA_SCHEMA.md              # Required CSV column specifications
    └── REPRODUCIBILITY_NOTES.md    # Numerical reproducibility caveats
```

---

## 4. Module-Function Map

### 4.1 `src/data_preprocessing.py`

| Function | Section | Output |
|---|---|---|
| `partition_phase(progress_rate, ...)` | 3.2.1 | Categorical lifecycle_phase (3 classes) |
| `cyclical_encode(values, period, prefix)` | 3.2.2 | DataFrame with sin/cos columns |
| `compute_site_cumulative(df, ...)` | 3.2.3 | Leakage-safe site cumulative count |
| `compute_subcontractor_risk(df, ...)` | 3.2.4 | Leakage-safe subcontractor risk score |
| `apply_class_mapping(values, json_path)` | 3.3 / Appendix A | KOSHA-aligned consolidated class labels |
| `engineer_features(df_raw, config)` | end-to-end | Full 12-predictor DataFrame |

### 4.2 `src/model_training.py`

| Function | Section | Output |
|---|---|---|
| `build_xgb_multiclass(n_classes, config)` | 3.4.2 | Configured XGBoost classifier |
| `cross_validate_multiclass(X, y, n_classes, config)` | 3.4 / 4.1 | 3-fold CV metrics (Table 3) |
| `compare_baselines(X, y, n_classes, config)` | 3.4.3 | DataFrame of XGB/LGBM/Stacking comparison (Table 2) |
| `evaluate_classifier_chain(X, Y, config)` | 3.4.4 / 4.2.2 | Independent vs Chain WF1 per target (Table 4) |
| `tune_binary_classifier(X, y, config)` | 3.5 / 4.7 | Optuna study + best params + AUC/Kappa |

### 4.3 `src/shap_analysis.py`

| Function | Section | Output |
|---|---|---|
| `compute_global_shap(model, X_test)` | 3.6.1 / 4.3.1 | DataFrame of mean |SHAP| per feature (Table 5) |
| `compute_group_shap(model, X_test, grouping_col, top_k)` | 3.6.2 / 4.4 | Top-K SHAP features per group |
| `explain_single_instance(model, x, class_index)` | 3.6.3 | SHAP contribution table for one incident |
| `bootstrap_shap_stability(X, y, config, n_classes, top_k)` | 3.7.2 / 4.8.1 | ρ ± 95% CI across 40 resamples |
| `permutation_importance_check(...)` | 3.7.3 / 4.8.2 | Permutation IM + Spearman vs SHAP |
| `binary_multiclass_consistency(...)` | 3.7.1 / 4.8.3 | Top-K overlap + Spearman ρ |

### 4.4 `src/eval_robustness.py`

| Function | Section | Output |
|---|---|---|
| `verify_no_temporal_leakage(df, ...)` | 4.8.2 | Leakage check (max diff + corr) |
| `four_scenario_temporal_validation(X, y, year, ...)` | 4.8.3-4 | AUC/Kappa for 4 scenarios |
| `distribution_rank_consistency(study, kosha, top_k)` | 4.9.1 | Spearman ρ + Top-K overlap |
| `distribution_comparison_table(study, kosha)` | 4.9.2 | Table 9 reconstruction |
| `kosha_yearly_tvd(kosha_df, ...)` | 4.9.4 | Year-to-year Total Variation Distance |

---

## 5. Expected Numerical Results

When run on the original near-miss dataset (8,979 records, 27 sites, 2017–2021) and the KOSHA 2017–2023 microdata (200,886 records), the pipeline should reproduce the following key results within ±0.005:

| Metric | Manuscript value | Reproducibility tolerance |
|---|---|---|
| Y1 multi-class Cohen's Kappa | 0.07–0.15 | ±0.01 |
| Binary classifier AUC | 0.704 ± 0.013 | ±0.005 |
| Binary classifier Kappa | 0.216 ± 0.009 | ±0.005 |
| Bootstrap SHAP stability ρ | 0.614 (40 resamples) | ±0.05 (stochastic) |
| Permutation Importance ρ | 0.671 (p = 0.017) | ±0.02 |
| Binary vs multi-class Top-5 ρ | 0.700 (overlap 4/5) | exact |
| KOSHA Spearman ρ (2017–2018) | 0.738 (p = 0.037) | exact (deterministic) |
| KOSHA Top-5 overlap | 4/5 | exact (deterministic) |
| Average yearly TVD (KOSHA) | 3.0 pp | exact (deterministic) |

Stochastic variation (±0.01 to ±0.05) arises from bootstrap resampling and Optuna's TPE sampler; deterministic results (KOSHA distribution rank/overlap, yearly TVD) should match exactly.

---

## 6. Citation

If you use this code, please cite the manuscript:

```bibtex
@article{Lee2026Diagnostic,
  author  = {Joosung Lee},
  title   = {From Reactive Records to Proactive Indicators: An Explainable Diagnostic
             Framework for Lifecycle-Phase Near-Miss Risk in Construction},
  journal = {Safety Science},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## 7. License

The Python implementation code in this Supplementary Material is released under the **MIT License** (see `LICENSE`).

The KOSHA-aligned consolidated class mapping dictionaries (`configs/Y{1,2,3}_mapping.json`) are released under **CC BY 4.0** and are derived from the manuscript's Appendix A.

The original near-miss data is subject to NDA with the data provider and is **not** released. The KOSHA national accident microdata referenced for external validation is the property of the Korea Occupational Safety and Health Agency and is publicly available under their open-data terms.

---

## 8. Contact

For questions about this code or the manuscript, please contact the corresponding author (see Title Page of the manuscript).

For bug reports or reproducibility issues, please open an issue on the project's GitHub/Zenodo deposit (link to be added upon acceptance).
