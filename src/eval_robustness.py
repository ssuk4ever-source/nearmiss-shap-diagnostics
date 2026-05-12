"""
Supplementary Material S1 — Robustness Evaluation Module

Implements the temporal-stability and external-validation analyses described
in Sections 3.7.4 and 3.8:

    Section 3.7.4 / 4.8.4   Temporal leakage validation (Step 4 of protocol)
                            - Full-data vs 2017-only vs 2018-only vs time-ordered split
                            - Cumcount/expanding-mean leakage check

    Section 3.8 / 4.9       External validation against KOSHA national microdata
                            - Distribution rank consistency (Spearman ρ)
                            - Top-K overlap
                            - Year-to-year Total Variation Distance (TVD)

Author: Joosung Lee
Reference: From Reactive Records to Proactive Indicators — Section 3.7-3.8
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import spearmanr


# =============================================================================
# Section 4.8.2 (leakage check): Cumcount/expanding-mean verification
# =============================================================================
def verify_no_temporal_leakage(df: pd.DataFrame,
                               site_col: str = "site_id",
                               subcontractor_col: str = "subcontractor_id",
                               time_col: str = "incident_datetime",
                               high_risk_col: str = "is_high_risk",
                               original_site_cum: str = "site_cumulative_incidents",
                               original_subcon_risk: str = "subcontractor_risk_score"
                               ) -> dict:
    """
    Independently re-compute the two leakage-sensitive features in strict
    time order, and verify that the result matches the original training-data
    values.

    Per Section 4.8.2 of the manuscript:
      - cumcount recomputation → max difference of 0
      - shift().expanding().mean() recomputation → correlation = 1.000

    A failure (non-zero difference or correlation < 1) would indicate
    that the original training data contains future-information leakage.

    Returns
    -------
    dict with max_diff_site_cum, corr_subcon_risk, pass.
    """
    df_sorted = df.sort_values([site_col, time_col]).copy()
    df_sorted["site_cum_recomputed"] = df_sorted.groupby(site_col).cumcount()

    df_sorted2 = df.sort_values([subcontractor_col, time_col]).copy()
    grp = df_sorted2.groupby(subcontractor_col)[high_risk_col]
    df_sorted2["subcon_risk_recomputed"] = (
        grp.shift(1).expanding().mean().reset_index(level=0, drop=True)
    )

    max_diff = np.abs(
        df_sorted[original_site_cum].astype(float)
        - df_sorted["site_cum_recomputed"].astype(float)
    ).max()

    mask = df_sorted2[original_subcon_risk].notna() & df_sorted2["subcon_risk_recomputed"].notna()
    corr = df_sorted2.loc[mask, original_subcon_risk].corr(
        df_sorted2.loc[mask, "subcon_risk_recomputed"]
    )

    return {
        "max_diff_site_cumulative": float(max_diff),
        "correlation_subcontractor_risk": float(corr),
        "pass_no_leakage": bool((max_diff == 0) and (np.isclose(corr, 1.0, atol=1e-9))),
    }


# =============================================================================
# Section 4.8.3 / 4.8.4: Four-scenario temporal validation
# =============================================================================
def four_scenario_temporal_validation(X: pd.DataFrame,
                                      y_binary: pd.Series,
                                      year_col: pd.Series,
                                      best_binary_params: dict,
                                      n_splits: int = 3,
                                      random_state: int = 42) -> dict:
    """
    Reproduce the four-scenario temporal validation reported in Section 4.8.3:

      1) Full-data stratified 3-fold CV          (AUC 0.704, Kappa 0.216)
      2) 2017-only stratified 3-fold CV           (AUC 0.730, Kappa 0.223)
      3) 2018-only stratified 3-fold CV           (AUC 0.617, Kappa 0.159)
      4) Time-ordered split: train 2017, test 2018 (AUC 0.535, Kappa 0.016)

    Scenarios 1-3 share the same data property (distribution within a single
    or pooled period). Scenario 4 directly probes temporal generalization
    across the distributional shift documented in Section 4.9.4
    (KOSHA TVD 3.0 pp/year on average).

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y_binary : pd.Series
        Binary high-risk target.
    year_col : pd.Series
        Year of incident, aligned with X rows.
    best_binary_params : dict
        Best hyperparameters from Optuna tuning (Section 3.5).

    Returns
    -------
    dict with auc and kappa for each of the four scenarios.
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y_binary)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def _cv_auc_kappa(Xs, ys):
        aucs, kappas = [], []
        for tr, te in cv.split(Xs, ys):
            sw = compute_sample_weight(class_weight="balanced", y=ys[tr])
            m = xgb.XGBClassifier(
                **best_binary_params,
                objective="binary:logistic", eval_metric="auc",
                tree_method="hist", random_state=42, n_jobs=-1,
            )
            m.fit(Xs.iloc[tr], ys[tr], sample_weight=sw)
            proba = m.predict_proba(Xs.iloc[te])[:, 1]
            pred = (proba >= 0.5).astype(int)
            aucs.append(roc_auc_score(ys[te], proba))
            kappas.append(cohen_kappa_score(ys[te], pred))
        return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(kappas)), float(np.std(kappas))

    results = {}

    # Scenario 1: Full data
    auc_m, auc_s, k_m, k_s = _cv_auc_kappa(X.reset_index(drop=True), y_enc)
    results["full_data_cv"] = {"auc_mean": auc_m, "auc_std": auc_s,
                               "kappa_mean": k_m, "kappa_std": k_s}

    # Scenario 2: 2017-only
    mask_2017 = (year_col == 2017).values
    if mask_2017.sum() > 100:
        auc_m, auc_s, k_m, k_s = _cv_auc_kappa(
            X.loc[mask_2017].reset_index(drop=True), y_enc[mask_2017]
        )
        results["only_2017_cv"] = {"auc_mean": auc_m, "auc_std": auc_s,
                                    "kappa_mean": k_m, "kappa_std": k_s}

    # Scenario 3: 2018-only
    mask_2018 = (year_col == 2018).values
    if mask_2018.sum() > 100:
        auc_m, auc_s, k_m, k_s = _cv_auc_kappa(
            X.loc[mask_2018].reset_index(drop=True), y_enc[mask_2018]
        )
        results["only_2018_cv"] = {"auc_mean": auc_m, "auc_std": auc_s,
                                    "kappa_mean": k_m, "kappa_std": k_s}

    # Scenario 4: Time-ordered split (train 2017, test 2018)
    if mask_2017.sum() > 100 and mask_2018.sum() > 100:
        sw_tr = compute_sample_weight(class_weight="balanced", y=y_enc[mask_2017])
        m = xgb.XGBClassifier(
            **best_binary_params,
            objective="binary:logistic", eval_metric="auc",
            tree_method="hist", random_state=42, n_jobs=-1,
        )
        m.fit(X.loc[mask_2017], y_enc[mask_2017], sample_weight=sw_tr)
        proba_te = m.predict_proba(X.loc[mask_2018])[:, 1]
        pred_te = (proba_te >= 0.5).astype(int)
        results["time_ordered_2017_to_2018"] = {
            "auc": float(roc_auc_score(y_enc[mask_2018], proba_te)),
            "kappa": float(cohen_kappa_score(y_enc[mask_2018], pred_te)),
        }

    return results


# =============================================================================
# Section 4.9.1: Distribution rank consistency (Spearman)
# =============================================================================
def distribution_rank_consistency(study_counts: pd.Series,
                                  kosha_counts: pd.Series,
                                  top_k: int = 5) -> dict:
    """
    Compute the Spearman rank correlation between the study sample's
    accident-type distribution and the KOSHA national-statistics distribution,
    reproducing Section 4.9.1 (ρ = 0.738, p = 0.037 in the manuscript).

    Also reports the Top-K category overlap (4/5 in the manuscript).

    Parameters
    ----------
    study_counts : pd.Series
        Per-category counts from the study sample (index = consolidated class).
    kosha_counts : pd.Series
        Per-category counts from KOSHA aligned with the same 8 consolidated classes.
    top_k : int
        Number of top categories for overlap.

    Returns
    -------
    dict with spearman_rho, spearman_p, top_k_overlap, overlap_ratio.
    """
    common_idx = sorted(set(study_counts.index) & set(kosha_counts.index))
    if len(common_idx) < 2:
        return {"error": "Insufficient common categories"}

    study_ranks = study_counts.loc[common_idx].rank(ascending=False)
    kosha_ranks = kosha_counts.loc[common_idx].rank(ascending=False)
    rho, p = spearmanr(study_ranks, kosha_ranks)

    study_top = study_counts.sort_values(ascending=False).head(top_k).index.tolist()
    kosha_top = kosha_counts.sort_values(ascending=False).head(top_k).index.tolist()
    overlap = [c for c in study_top if c in kosha_top]

    return {
        "n_categories_compared": len(common_idx),
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        "top_k": top_k,
        "study_top_k": study_top,
        "kosha_top_k": kosha_top,
        "top_k_overlap_set": overlap,
        "top_k_overlap_count": len(overlap),
        "top_k_overlap_ratio": len(overlap) / top_k,
    }


# =============================================================================
# Section 4.9.4: Year-to-year Total Variation Distance (TVD)
# =============================================================================
def total_variation_distance(p: pd.Series, q: pd.Series) -> float:
    """
    TVD(p, q) = 0.5 * sum |p_i - q_i| over aligned probability distributions.

    Per Section 4.9.4, the average year-to-year TVD on KOSHA microdata is
    3.0 percentage points, with cumulative shift accelerating from 1.6 pp
    (2017-2018) to 5.1 pp (2022-2023).
    """
    common = sorted(set(p.index) & set(q.index))
    p_norm = p.loc[common] / p.loc[common].sum()
    q_norm = q.loc[common] / q.loc[common].sum()
    return float(0.5 * (p_norm - q_norm).abs().sum())


def kosha_yearly_tvd(kosha_df: pd.DataFrame,
                     year_col: str = "year",
                     category_col: str = "accident_type_consolidated"
                     ) -> pd.DataFrame:
    """
    Compute the year-to-year TVD on the KOSHA accident-type distribution,
    reproducing Section 4.9.4 (Table 9 / Figure 3 narrative).

    Returns
    -------
    pd.DataFrame indexed by (year_t, year_t+1) with columns ['tvd_pp', 'tvd_pct'].
    """
    years = sorted(kosha_df[year_col].unique())
    rows = []
    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i + 1]
        p = kosha_df[kosha_df[year_col] == y1][category_col].value_counts()
        q = kosha_df[kosha_df[year_col] == y2][category_col].value_counts()
        tvd = total_variation_distance(p, q)
        rows.append({"year_t": y1, "year_t1": y2,
                     "tvd_pp": tvd * 100, "tvd_fraction": tvd})
    return pd.DataFrame(rows)


# =============================================================================
# Section 4.9.2: Distribution comparison table
# =============================================================================
def distribution_comparison_table(study_counts: pd.Series,
                                   kosha_counts: pd.Series) -> pd.DataFrame:
    """
    Build the side-by-side distribution comparison table reported in
    Section 4.9.2 (Table 9): consolidated class, study %, KOSHA %, rank gap.
    """
    common = sorted(set(study_counts.index) | set(kosha_counts.index))
    study_pct = (study_counts.reindex(common).fillna(0) / study_counts.sum() * 100).round(2)
    kosha_pct = (kosha_counts.reindex(common).fillna(0) / kosha_counts.sum() * 100).round(2)
    study_rank = study_counts.reindex(common).fillna(0).rank(ascending=False, method="min")
    kosha_rank = kosha_counts.reindex(common).fillna(0).rank(ascending=False, method="min")
    return pd.DataFrame({
        "consolidated_class": common,
        "study_pct": study_pct.values,
        "kosha_pct": kosha_pct.values,
        "study_rank": study_rank.values.astype(int),
        "kosha_rank": kosha_rank.values.astype(int),
        "rank_gap": (study_rank - kosha_rank).abs().astype(int).values,
    }).sort_values("study_rank")


if __name__ == "__main__":
    print("Robustness evaluation module loaded. Exposes:")
    print("  - verify_no_temporal_leakage()       [Section 4.8.2]")
    print("  - four_scenario_temporal_validation() [Section 4.8.3]")
    print("  - distribution_rank_consistency()    [Section 4.9.1]")
    print("  - distribution_comparison_table()    [Section 4.9.2 / Table 9]")
    print("  - kosha_yearly_tvd()                  [Section 4.9.4]")
