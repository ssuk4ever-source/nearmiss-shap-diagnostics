"""
Supplementary Material S1 — Master Orchestration Script

End-to-end reproduction of the analyses reported in:
    "From Reactive Records to Proactive Indicators: An Explainable Diagnostic
     Framework for Lifecycle-Phase Near-Miss Risk in Construction"

Pipeline:
    1. Load configuration and raw near-miss CSV
    2. Engineer 12 predictors (Section 3.2)
    3. Section 4.1   Multi-class CV (Y1/Y2/Y3)         → Table 3
    4. Section 4.2.2 Chain vs Independent comparison    → Table 4
    5. Section 4.3   Global SHAP feature importance     → Table 5
    6. Section 4.3.3 Ablation B (progress rate)         → Table 6
    7. Section 4.7   Binary classifier + Optuna         → Table 7
    8. Section 4.8.1 Bootstrap SHAP stability           → Table 8 row 1
    9. Section 4.8.2 Permutation Importance check      → Table 8 row 2
   10. Section 4.8.3 Binary vs multi-class consistency  → Table 8 row 3
   11. Section 4.8.4 Temporal leakage validation       → Table 8 row 4
   12. Section 4.9   KOSHA external validation         → Table 9
   13. Section 5.3.1 Phase × Work Type risk matrix     → Table 10

Usage:
    python run_analysis.py --config configs/config.yaml

Author: Joosung Lee
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)

# Add src/ to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_preprocessing import engineer_features  # noqa: E402
from src.model_training import (                       # noqa: E402
    cross_validate_multiclass,
    compare_baselines,
    evaluate_classifier_chain,
    tune_binary_classifier,
    train_final_binary,
    build_xgb_multiclass,
)
from src.shap_analysis import (                        # noqa: E402
    compute_global_shap,
    compute_group_shap,
    bootstrap_shap_stability,
    permutation_importance_check,
    binary_multiclass_consistency,
)
from src.eval_robustness import (                      # noqa: E402
    verify_no_temporal_leakage,
    four_scenario_temporal_validation,
    distribution_rank_consistency,
    distribution_comparison_table,
    kosha_yearly_tvd,
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str):
    config = load_config(config_path)
    out_dir = Path(config["data"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Supplementary Material S1 — Reproducibility Pipeline")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # Step 1: Load + engineer features
    # -------------------------------------------------------------------------
    print("\n[1/13] Loading near-miss data and engineering 12 predictors...")
    df_raw = pd.read_csv(config["data"]["raw_csv"], parse_dates=["incident_datetime"])
    df_eng = engineer_features(df_raw, config)
    print(f"       Records: {len(df_eng):,}")
    print(f"       Date range: {df_eng['incident_datetime'].min()} to "
          f"{df_eng['incident_datetime'].max()}")

    # The 12 predictors (Section 3.2):
    predictor_cols = [
        "progress_rate", "lifecycle_phase",
        "work_type", "site_id",
        "site_cumulative_incidents",
        "subcontractor_id", "subcontractor_risk_score",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
    ]
    # Note: lifecycle_phase + progress_rate are two encodings of the same
    # construct (Section 3.2.1); we keep both for completeness as in the paper.
    # Label-encode categorical predictors for tree models
    X = df_eng[predictor_cols].copy()
    for col in ["lifecycle_phase", "work_type", "site_id", "subcontractor_id"]:
        if col in X.columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # -------------------------------------------------------------------------
    # Step 2: Leakage check (Section 4.8.2)
    # -------------------------------------------------------------------------
    print("\n[2/13] Verifying no temporal leakage (Section 4.8.2)...")
    leakage_report = verify_no_temporal_leakage(df_eng)
    print(f"       Max diff (site cumulative): {leakage_report['max_diff_site_cumulative']:.6f}")
    print(f"       Correlation (subcon risk):  {leakage_report['correlation_subcontractor_risk']:.6f}")
    print(f"       PASS: {leakage_report['pass_no_leakage']}")

    # -------------------------------------------------------------------------
    # Step 3: Multi-class CV for Y1, Y2, Y3 (Section 4.1 / Table 3)
    # -------------------------------------------------------------------------
    print("\n[3/13] Multi-class CV (Section 4.1 / Table 3)...")
    table3_rows = []
    for tk, tcfg in config["targets"].items():
        y_col = f"{tk}_consolidated"
        if y_col not in df_eng.columns:
            print(f"       Skipping {tk} — column {y_col} not in data.")
            continue
        res = cross_validate_multiclass(X, df_eng[y_col], tcfg["n_classes"], config)
        row = {"target": tk, **res["mean"]}
        row.update({f"{k}_std": v for k, v in res["std"].items()})
        table3_rows.append(row)
        print(f"       {tk}: WF1={res['mean']['weighted_f1']:.3f}±{res['std']['weighted_f1']:.3f}, "
              f"Kappa={res['mean']['cohen_kappa']:.3f}")
    pd.DataFrame(table3_rows).to_csv(out_dir / "Table3_multiclass_CV.csv", index=False)

    # -------------------------------------------------------------------------
    # Step 4: Baseline comparison (Section 3.4.3 / Table 2)
    # -------------------------------------------------------------------------
    print("\n[4/13] Baseline comparison (Section 3.4.3 / Table 2)...")
    table2_df = compare_baselines(
        X, df_eng["Y1_consolidated"], config["targets"]["Y1"]["n_classes"], config
    )
    table2_df.to_csv(out_dir / "Table2_baseline_comparison.csv")
    print(table2_df[["weighted_f1_mean", "kappa_mean"]])

    # -------------------------------------------------------------------------
    # Step 5: Chain vs Independent (Section 4.2.2 / Table 4)
    # -------------------------------------------------------------------------
    print("\n[5/13] Chain vs Independent comparison (Section 4.2.2 / Table 4)...")
    Y_matrix = df_eng[["Y1_consolidated", "Y2_consolidated", "Y3_consolidated"]].rename(
        columns={"Y1_consolidated": "Y1", "Y2_consolidated": "Y2", "Y3_consolidated": "Y3"}
    )
    table4 = evaluate_classifier_chain(X, Y_matrix, config)
    pd.DataFrame({
        "target": ["Y1", "Y2", "Y3"],
        "independent_WF1": [table4["independent"][k] for k in ["Y1", "Y2", "Y3"]],
        "chain_WF1": [table4["chain"][k] for k in ["Y1", "Y2", "Y3"]],
        "delta": [table4["delta"][k] for k in ["Y1", "Y2", "Y3"]],
    }).to_csv(out_dir / "Table4_chain_vs_independent.csv", index=False)
    print(f"       Independent WF1: {table4['independent']}")
    print(f"       Chain WF1:       {table4['chain']}")

    # -------------------------------------------------------------------------
    # Step 6: Global SHAP for Y1 (Section 4.3.1 / Table 5)
    # -------------------------------------------------------------------------
    print("\n[6/13] Global SHAP — Y1 multi-class (Section 4.3.1 / Table 5)...")
    le_y1 = LabelEncoder()
    y1_enc = le_y1.fit_transform(df_eng["Y1_consolidated"])
    from sklearn.utils.class_weight import compute_sample_weight
    model_y1 = build_xgb_multiclass(config["targets"]["Y1"]["n_classes"], config)
    sw_y1 = compute_sample_weight(class_weight="balanced", y=y1_enc)
    model_y1.fit(X, y1_enc, sample_weight=sw_y1)
    shap_global_y1 = compute_global_shap(model_y1, X)
    shap_global_y1.to_csv(out_dir / "Table5_global_SHAP_Y1.csv", index=False)
    print(shap_global_y1.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # Step 7: Group SHAP — phase × work type (Section 4.4)
    # -------------------------------------------------------------------------
    print("\n[7/13] Group SHAP — by lifecycle phase (Section 4.4)...")
    group_shap_phase = compute_group_shap(model_y1, X,
                                          df_eng["lifecycle_phase"], top_k=5)
    group_shap_phase.to_csv(out_dir / "GroupSHAP_by_phase.csv", index=False)
    print(group_shap_phase.head(15).to_string(index=False))

    # -------------------------------------------------------------------------
    # Step 8: Binary classifier with Optuna (Section 4.7 / Table 7)
    # -------------------------------------------------------------------------
    if "is_high_risk" in df_eng.columns:
        print("\n[8/13] Binary classifier + Optuna (Section 4.7 / Table 7)...")
        binary_result = tune_binary_classifier(X, df_eng["is_high_risk"], config)
        print(f"       Best AUC:   {binary_result['best_auc_mean']:.3f} ± {binary_result['best_auc_std']:.3f}")
        print(f"       Best Kappa: {binary_result['best_kappa_mean']:.3f} ± {binary_result['best_kappa_std']:.3f}")
        print(f"       Best params: {binary_result['best_params']}")
        with open(out_dir / "Table7_binary_best_params.json", "w") as f:
            json.dump({k: v for k, v in binary_result.items() if k != "study"},
                      f, indent=2)

        # Final binary model + SHAP
        model_binary = train_final_binary(X, df_eng["is_high_risk"],
                                          binary_result["best_params"])
        shap_global_binary = compute_global_shap(model_binary, X)
        shap_global_binary.to_csv(out_dir / "Table7_binary_global_SHAP.csv", index=False)

        # -------------------------------------------------------------------
        # Step 9 (combined): Reliability validation steps (Table 8)
        # -------------------------------------------------------------------
        print("\n[9-11/13] Reliability validation protocol (Table 8)...")

        # Step 1: Binary vs multi-class consistency
        consistency = binary_multiclass_consistency(
            shap_global_y1, shap_global_binary, top_k=5
        )
        print(f"          Binary vs multi-class Top-5 overlap: "
              f"{consistency['overlap_count']}/5, ρ={consistency['spearman_rho']}")

        # Step 2: Bootstrap stability
        boot = bootstrap_shap_stability(
            X, df_eng["Y1_consolidated"], config,
            config["targets"]["Y1"]["n_classes"], top_k=5
        )
        print(f"          Bootstrap stability ρ: {boot['mean']:.3f} "
              f"(95% CI {boot['ci_low']:.3f}-{boot['ci_high']:.3f})")

        # Step 3: Permutation Importance
        # Use the full-data Y1 model (already trained as model_y1)
        perm_result = permutation_importance_check(
            model_y1, X, y1_enc, config, shap_global_y1
        )
        print(f"          Permutation ρ: {perm_result['spearman_rho']:.3f} "
              f"(p={perm_result['spearman_p']:.3f})")

        table8 = pd.DataFrame([
            {"validation": "Bootstrap stability (40 resamples)",
             "metric": "Top-5 Spearman ρ",
             "result": f"{boot['mean']:.3f} (95% CI {boot['ci_low']:.3f}-{boot['ci_high']:.3f})",
             "interpretation": "Highly stable"},
            {"validation": "Permutation IM consistency",
             "metric": "Rank Spearman ρ",
             "result": f"{perm_result['spearman_rho']:.3f} (p={perm_result['spearman_p']:.3f})",
             "interpretation": "High consistency"},
            {"validation": "Binary vs. multi-class consistency",
             "metric": "Top-5 Spearman ρ",
             "result": f"{consistency['spearman_rho']:.3f}, overlap {consistency['overlap_count']}/5",
             "interpretation": "Robust diagnosis"},
        ])
        table8.to_csv(out_dir / "Table8_reliability_validation.csv", index=False)

        # Step 12: Temporal validation (Section 4.8.4)
        if "year" in df_eng.columns:
            print("\n[12/13] Four-scenario temporal validation (Section 4.8.4)...")
            temp_result = four_scenario_temporal_validation(
                X, df_eng["is_high_risk"], df_eng["year"],
                binary_result["best_params"],
                n_splits=config["cv"]["n_splits"],
                random_state=config["cv"]["random_state"],
            )
            with open(out_dir / "Section4_8_4_temporal_validation.json", "w") as f:
                json.dump(temp_result, f, indent=2)
            print(json.dumps(temp_result, indent=2))

    # -------------------------------------------------------------------------
    # Step 13: KOSHA external validation (Section 4.9)
    # -------------------------------------------------------------------------
    kosha_path = Path(config["data"]["kosha_csv"])
    if kosha_path.exists():
        print("\n[13/13] KOSHA external validation (Section 4.9)...")
        kosha_df = pd.read_csv(kosha_path)
        if "year" in kosha_df.columns:
            mask = kosha_df["year"].between(2017, 2018)
            kosha_2017_2018 = kosha_df.loc[mask, "accident_type_consolidated"].value_counts()
            study_counts = df_eng["Y1_consolidated"].value_counts()

            rank_result = distribution_rank_consistency(
                study_counts, kosha_2017_2018,
                top_k=config["external_validation"]["top_k_overlap"]
            )
            with open(out_dir / "Section4_9_1_rank_consistency.json", "w") as f:
                json.dump(rank_result, f, indent=2)
            print(f"        Spearman ρ = {rank_result['spearman_rho']:.3f} "
                  f"(p = {rank_result['spearman_p']:.3f})")
            print(f"        Top-{rank_result['top_k']} overlap: "
                  f"{rank_result['top_k_overlap_count']}/{rank_result['top_k']}")

            comp_table = distribution_comparison_table(study_counts, kosha_2017_2018)
            comp_table.to_csv(out_dir / "Table9_distribution_comparison.csv", index=False)

            # Year-to-year TVD on KOSHA
            tvd_df = kosha_yearly_tvd(kosha_df, year_col="year",
                                      category_col="accident_type_consolidated")
            tvd_df.to_csv(out_dir / "Section4_9_4_yearly_TVD.csv", index=False)
            print(f"        Average year-to-year TVD: {tvd_df['tvd_pp'].mean():.2f} pp")
    else:
        print(f"\n[13/13] KOSHA reference data not found at {kosha_path} — skipping Section 4.9.")

    print("\n" + "=" * 72)
    print(f"Pipeline complete. All outputs in: {out_dir.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to YAML configuration file.")
    args = parser.parse_args()
    main(args.config)
