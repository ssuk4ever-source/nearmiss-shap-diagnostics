"""
Smoke test: verify the pipeline runs end-to-end on a small synthetic dataset.

This test does NOT validate the manuscript's numerical findings — those require
the actual near-miss data. It only verifies that:
    - All imports work
    - The 12-predictor engineering runs without errors
    - XGBoost training succeeds
    - SHAP attribution returns expected shape
    - The 4-step reliability protocol completes

Run from the supplementary/ directory:
    python smoke_test.py
"""

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 72)
print("Supplementary Material S1 — Smoke Test")
print("=" * 72)

# -----------------------------------------------------------------------------
# 1. Synthesize a small near-miss dataset
# -----------------------------------------------------------------------------
print("\n[1] Synthesizing 500-record near-miss dataset...")
rng = np.random.default_rng(42)
n = 500
df_syn = pd.DataFrame({
    "incident_datetime": pd.date_range("2017-01-01", periods=n, freq="6h"),
    "site_id": rng.choice([f"S{i:03d}" for i in range(10)], size=n),
    "subcontractor_id": rng.choice([f"SC{i:03d}" for i in range(20)], size=n),
    "progress_rate": rng.uniform(0, 100, size=n),
    "work_type": rng.choice(["concrete", "formwork", "MEP", "scaffolding",
                              "finishing", "demolition"], size=n),
    "accident_type_orig": rng.choice([
        "Slip (넘어짐)", "Fall (떨어짐)", "Cut/Puncture (절단·베임·찔림)",
        "Collision (부딪힘)", "Falling/Flying object (맞음)",
    ], size=n),
    "causative_agent_orig": rng.choice([
        "Ladder/Stairs/Walkway (사다리·계단·통로)", "Opening (개구부)",
        "Falling object/Load/Material (낙하물·자재·중량물)",
        "Scaffold (비계)", "Other (기타)",
    ], size=n),
    "injured_body_part_orig": rng.choice([
        "Leg (다리)", "Foot (발)", "Hand (손)", "Head (머리)",
    ], size=n),
    "is_high_risk": rng.choice([0, 1], size=n, p=[0.7, 0.3]),
})
print(f"    {len(df_syn)} records generated")

# -----------------------------------------------------------------------------
# 2. Load config and engineer features
# -----------------------------------------------------------------------------
print("\n[2] Loading config and engineering 12 predictors...")
import yaml
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

from src.data_preprocessing import engineer_features
df_eng = engineer_features(df_syn, config)
print(f"    Engineered shape: {df_eng.shape}")
print(f"    Lifecycle phase distribution: {df_eng['lifecycle_phase'].value_counts().to_dict()}")
print(f"    Y1 consolidated: {df_eng['Y1_consolidated'].value_counts().to_dict()}")

# -----------------------------------------------------------------------------
# 3. Prepare X for modeling
# -----------------------------------------------------------------------------
print("\n[3] Preparing feature matrix X...")
predictor_cols = [
    "progress_rate", "lifecycle_phase", "work_type", "site_id",
    "site_cumulative_incidents", "subcontractor_id", "subcontractor_risk_score",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
X = df_eng[predictor_cols].copy()
for col in ["lifecycle_phase", "work_type", "site_id", "subcontractor_id"]:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
print(f"    X shape: {X.shape}")

# -----------------------------------------------------------------------------
# 4. Multi-class CV (small)
# -----------------------------------------------------------------------------
print("\n[4] Running multi-class CV for Y1 (Section 4.1 / Table 3)...")
from src.model_training import cross_validate_multiclass, build_xgb_multiclass
# Reduce CV folds for speed
config["cv"]["n_splits"] = 2
config["xgboost"]["n_estimators"] = 30  # smaller for smoke test
n_classes_y1 = df_eng["Y1_consolidated"].nunique()
res_y1 = cross_validate_multiclass(X, df_eng["Y1_consolidated"], n_classes_y1, config)
print(f"    Mean WF1: {res_y1['mean']['weighted_f1']:.3f}, "
      f"Mean Kappa: {res_y1['mean']['cohen_kappa']:.3f}")

# -----------------------------------------------------------------------------
# 5. Global SHAP
# -----------------------------------------------------------------------------
print("\n[5] Computing Global SHAP (Section 3.6.1 / Table 5)...")
from src.shap_analysis import compute_global_shap
le_y1 = LabelEncoder()
y1_enc = le_y1.fit_transform(df_eng["Y1_consolidated"])
model_y1 = build_xgb_multiclass(n_classes_y1, config)
sw = compute_sample_weight(class_weight="balanced", y=y1_enc)
model_y1.fit(X, y1_enc, sample_weight=sw)
shap_global = compute_global_shap(model_y1, X)
print(f"    Top-5 features by |SHAP|:")
print(shap_global.head(5).to_string(index=False))

# -----------------------------------------------------------------------------
# 6. Group SHAP by lifecycle phase
# -----------------------------------------------------------------------------
print("\n[6] Computing Group SHAP by phase (Section 3.6.2)...")
from src.shap_analysis import compute_group_shap
group_shap = compute_group_shap(model_y1, X, df_eng["lifecycle_phase"], top_k=3)
print(group_shap.to_string(index=False))

# -----------------------------------------------------------------------------
# 7. Bootstrap stability (small)
# -----------------------------------------------------------------------------
print("\n[7] Bootstrap SHAP stability (Section 3.7.2; reduced to 5 resamples for smoke)...")
config["shap_validation"]["bootstrap"]["n_resamples"] = 5
from src.shap_analysis import bootstrap_shap_stability
boot = bootstrap_shap_stability(X, df_eng["Y1_consolidated"], config, n_classes_y1, top_k=5)
print(f"    Bootstrap ρ = {boot['mean']:.3f} "
      f"(95% CI {boot['ci_low']:.3f} - {boot['ci_high']:.3f})")

# -----------------------------------------------------------------------------
# 8. Permutation Importance check
# -----------------------------------------------------------------------------
print("\n[8] Permutation Importance check (Section 3.7.3)...")
config["shap_validation"]["permutation"]["n_repeats"] = 3
from src.shap_analysis import permutation_importance_check
perm = permutation_importance_check(model_y1, X, y1_enc, config, shap_global)
print(f"    Permutation ρ = {perm['spearman_rho']:.3f} "
      f"(p = {perm['spearman_p']:.3f})")

# -----------------------------------------------------------------------------
# 9. Leakage check
# -----------------------------------------------------------------------------
print("\n[9] Verifying no temporal leakage (Section 4.8.2)...")
from src.eval_robustness import verify_no_temporal_leakage
leakage = verify_no_temporal_leakage(df_eng)
print(f"    Max diff (site cumulative): {leakage['max_diff_site_cumulative']}")
print(f"    Correlation (subcon risk): {leakage['correlation_subcontractor_risk']:.6f}")
print(f"    PASS: {leakage['pass_no_leakage']}")

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("✅ SMOKE TEST PASSED — all modules executed without errors.")
print("=" * 72)
print("\nThis test does NOT validate the manuscript's numerical results;")
print("it only confirms that the pipeline runs end-to-end on synthetic data.")
print("For real numerical reproduction, see docs/REPRODUCIBILITY_NOTES.md.")
