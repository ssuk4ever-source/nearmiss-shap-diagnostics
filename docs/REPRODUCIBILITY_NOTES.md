# Reproducibility Notes

This document describes the determinism characteristics of each pipeline step, so that researchers can judge whether their reproduced numbers match the manuscript values within an acceptable tolerance.

---

## 1. Deterministic Steps (should match exactly)

The following steps produce **bit-exact** results given the same input data, the same library versions (pinned in `requirements.txt`), and the same `random_state` (set in `configs/config.yaml`):

| Section / Table | Step | Determinism source |
|---|---|---|
| 3.2 / 4.8.2 | 12-predictor engineering, leakage check | Pure pandas operations |
| 3.3 / Appendix A | KOSHA-aligned class mapping | Dictionary lookup |
| 3.4 / Table 3 | 3-fold stratified CV with `random_state=42` | Stratified fold seed |
| 3.4.3 / Table 2 | Baseline comparison | Same seed across algorithms |
| 4.9.1 / Table 9 | KOSHA distribution rank consistency, Top-K overlap | No randomness |
| 4.9.4 | Year-to-year TVD on KOSHA | No randomness |

**Expected behavior**: Reproduced values should match the manuscript values within ±0.001 (rounding error in serialized floating-point output).

---

## 2. Approximately Reproducible Steps (small variation expected)

The following steps involve resampling or Bayesian search; small numerical variation is expected but should remain within ±0.02 of the manuscript values:

| Section / Table | Step | Variation source |
|---|---|---|
| 3.5 / 4.7 / Table 7 | Optuna Bayesian hyperparameter search | TPE sampler randomness |
| 3.7.2 / 4.8.1 / Table 8 row 1 | Bootstrap SHAP stability (40 resamples) | Resampling with replacement |
| 3.7.3 / 4.8.2 / Table 8 row 2 | Permutation Importance | Random permutation order |
| 4.8.3 / 4.8.4 | Temporal validation (CV folds) | Stratified shuffle |

**Expected behavior**: Reproduced central tendencies should match within ±0.02 (e.g., bootstrap ρ within 0.595–0.635 of the manuscript's 0.614).

If you observe a discrepancy larger than ±0.05 in any of these metrics, please:
1. Verify your `random_state` values match those in `configs/config.yaml` (default: 42)
2. Verify the package versions match `requirements.txt` exactly
3. Verify the input data structure matches `docs/DATA_SCHEMA.md`

---

## 3. Library-Version-Sensitive Steps

The following steps can differ slightly across XGBoost versions due to default histogram-bin handling:

| Step | Sensitive to |
|---|---|
| XGBoost multi-class training | `xgboost==2.0.3` (pinned). Versions 1.7.x may produce ±0.005 differences in WF1. |
| LightGBM baseline | `lightgbm==4.3.0` (pinned). |
| SHAP TreeExplainer | `shap==0.45.0` (pinned). Older versions return 2D vs 3D arrays differently for multi-class; the code handles both. |

If you upgrade these libraries:
- XGBoost 2.x: results should be stable.
- SHAP ≥ 0.43: API changes are handled.
- Major changes (XGBoost 3.x, when released) may require code updates.

---

## 4. Computational Resource Requirements

| Step | Approximate runtime | Memory | Notes |
|---|---|---|---|
| Section 4.1 multi-class CV (Y1, Y2, Y3) | 30–60 sec total | <500 MB | 3-fold × 3 targets × 125 trees |
| Section 4.2.2 Chain vs Independent | 1–2 min | <500 MB | Sklearn ClassifierChain wraps 3 models |
| Section 4.3 Global SHAP | 10–30 sec | <500 MB | TreeSHAP is fast for tree models |
| Section 4.7 Optuna binary tuning | 5–15 min | <500 MB | 30 trials × 3-fold CV |
| Section 4.8.1 Bootstrap stability | 20–40 min | <500 MB | 40 resamples × full training |
| Section 4.9 KOSHA external validation | 5–10 sec | <500 MB | Aggregate statistics only |

Total end-to-end runtime: **approximately 30–60 minutes** on a single modern laptop (8-core Intel/AMD or Apple Silicon).

GPU is not required. No deep learning model is used.

---

## 5. Operating System Compatibility

Tested on:
- macOS 14 (Apple Silicon arm64)
- Ubuntu 22.04 (x86_64)
- Windows 11 + WSL2

Native Windows (without WSL) should also work; LightGBM and XGBoost both ship official Windows wheels.

---

## 6. Common Pitfalls

### 6.1 `subcontractor_risk_score` NaN at first incident

For each subcontractor's very first incident, `shift(1)` produces NaN (no prior data). The pipeline handles this by filling with the **global mean**, which corresponds to the "cold-start" handling described in Section 3.2.4 of the manuscript. This is the most defensible choice; alternatives (e.g., using 0 or per-site mean) will produce slightly different SHAP values.

### 6.2 Multi-class target with rare classes

If a consolidated class has fewer than ~50 records, stratified CV may fail or produce unstable estimates. The manuscript's smallest class is "Environmental factors" (Y2, 26 records); when reproducing with your own data, verify all consolidated classes satisfy this minimum size.

### 6.3 Date parsing

`incident_datetime` must be parseable by `pd.to_datetime()`. ISO 8601 (e.g., `2018-03-12 14:30:00`) is recommended. Korean-locale date strings (e.g., `2018년 3월 12일`) require explicit format spec.

### 6.4 SHAP version differences

`shap.TreeExplainer().shap_values(X)` returns either:
- a list of (n_samples × n_features) arrays (one per class) — older versions
- a 3D ndarray (n_samples × n_features × n_classes) — newer versions

The provided code handles both cases via `isinstance(shap_values, list)` and `.ndim == 3` checks.

---

## 7. Verifying Your Reproduction

After running `python run_analysis.py --config configs/config.yaml`, compare the output CSVs in `outputs/` against the manuscript values:

```python
import pandas as pd

# Table 3 — multi-class CV
t3 = pd.read_csv("outputs/Table3_multiclass_CV.csv")
print(t3[["target", "cohen_kappa", "weighted_f1"]])
# Expected:
# Y1: kappa 0.07-0.15, WF1 ~0.35
# Y2: kappa 0.09-0.16, WF1 ~0.37
# Y3: kappa 0.10-0.18, WF1 ~0.40

# Table 8 — reliability validation
t8 = pd.read_csv("outputs/Table8_reliability_validation.csv")
print(t8.to_string(index=False))
# Expected:
# Bootstrap stability ρ ≈ 0.614 (95% CI 0.100-1.000)
# Permutation ρ ≈ 0.671 (p ≈ 0.017)
# Binary vs multi-class ρ ≈ 0.700 (overlap 4/5)

# Section 4.9.1 — KOSHA rank consistency
import json
with open("outputs/Section4_9_1_rank_consistency.json") as f:
    r = json.load(f)
print(f"Spearman ρ = {r['spearman_rho']:.3f}, Top-5 overlap = {r['top_k_overlap_count']}/5")
# Expected: ρ = 0.738, overlap = 4/5
```

If your reproduced values fall within the tolerances stated in Section 5 of the manuscript's README, the pipeline is reproducing the analysis correctly.

---

## 8. Reporting Reproducibility Issues

If you encounter a metric that differs by more than the stated tolerance, please prepare a minimal reproducible example (your CSV head, your `config.yaml` diff, the observed vs expected value) and contact the corresponding author.
