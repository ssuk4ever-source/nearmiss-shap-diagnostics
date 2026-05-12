"""
Supplementary Material S1 — SHAP Analysis Module

Implements the three-tier SHAP explanatory framework (Section 3.6) and the
four-step reliability validation protocol (Section 3.7):

    Section 3.6.1  Global level   — mean |SHAP| across all test samples
    Section 3.6.2  Group level    — decomposition by phase / work type / cell
    Section 3.6.3  Instance level — waterfall plots for individual incidents

    Section 3.7.1  Step 1: Binary vs multi-class consistency
    Section 3.7.2  Step 2: Bootstrap stability (40 resamples)
    Section 3.7.3  Step 3: Permutation Importance cross-check
    Section 3.7.4  Step 4: Temporal leakage validation (see eval_robustness.py)

Author: Joosung Lee
Reference: From Reactive Records to Proactive Indicators — Section 3.6-3.7
"""

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import spearmanr


# =============================================================================
# Section 3.6.1: Global SHAP — organizational decision tier
# =============================================================================
def compute_global_shap(model: xgb.XGBClassifier,
                        X_test: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean |SHAP| across all test samples (Section 3.6.1).

    For multi-class XGBoost, SHAP returns one matrix per class; we aggregate
    across classes by summing |SHAP| then averaging across samples, which
    yields the "Global" feature importance reported in Section 4.3 (Table 5).

    Parameters
    ----------
    model : xgb.XGBClassifier
        Trained XGBoost model (multi-class or binary).
    X_test : pd.DataFrame
        Test-set feature matrix (used for SHAP background).

    Returns
    -------
    pd.DataFrame with columns ['feature', 'mean_abs_shap'], sorted descending.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Multi-class returns 3D array (samples, features, classes) for newer SHAP,
    # or list of 2D arrays for older SHAP. Handle both.
    if isinstance(shap_values, list):
        # list of (n_samples, n_features) — sum across classes
        abs_shap = np.sum([np.abs(sv) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        abs_shap = np.abs(shap_values).sum(axis=2)  # sum across classes
    else:
        abs_shap = np.abs(shap_values)  # binary case

    mean_abs_shap = abs_shap.mean(axis=0)
    return (
        pd.DataFrame({
            "feature": X_test.columns,
            "mean_abs_shap": mean_abs_shap,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


# =============================================================================
# Section 3.6.2: Group SHAP — site-level decision tier
# =============================================================================
def compute_group_shap(model: xgb.XGBClassifier,
                       X_test: pd.DataFrame,
                       grouping_col: pd.Series,
                       top_k: int = 5) -> pd.DataFrame:
    """
    Decompose SHAP attribution by a categorical grouping variable
    (e.g., lifecycle_phase, work_type, or the (phase × work type) cell).

    For each group g, returns the top-k features ranked by mean |SHAP| within g.

    Parameters
    ----------
    model : xgb.XGBClassifier
    X_test : pd.DataFrame
    grouping_col : pd.Series
        Categorical labels aligned with X_test rows (e.g., lifecycle_phase).
    top_k : int
        Number of top features to retain per group.

    Returns
    -------
    pd.DataFrame with columns ['group', 'rank', 'feature', 'mean_abs_shap'].
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        abs_shap = np.sum([np.abs(sv) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        abs_shap = np.abs(shap_values).sum(axis=2)
    else:
        abs_shap = np.abs(shap_values)

    rows = []
    for group_label in grouping_col.dropna().unique():
        mask = (grouping_col == group_label).values
        if mask.sum() == 0:
            continue
        group_mean = abs_shap[mask].mean(axis=0)
        ranked = pd.DataFrame({
            "feature": X_test.columns,
            "mean_abs_shap": group_mean,
        }).sort_values("mean_abs_shap", ascending=False).head(top_k)
        for rank, (_, row) in enumerate(ranked.iterrows(), 1):
            rows.append({
                "group": group_label,
                "rank": rank,
                "feature": row["feature"],
                "mean_abs_shap": row["mean_abs_shap"],
            })
    return pd.DataFrame(rows)


# =============================================================================
# Section 3.6.3: Instance SHAP — incident-level decision tier
# =============================================================================
def explain_single_instance(model: xgb.XGBClassifier,
                            x_instance: pd.Series,
                            class_index: int = None) -> pd.DataFrame:
    """
    Generate the SHAP waterfall decomposition for a single incident.

    Parameters
    ----------
    model : xgb.XGBClassifier
    x_instance : pd.Series
        Single-row feature vector (one near-miss incident).
    class_index : int or None
        For multi-class models, the class to explain.
        None = binary or "aggregated multi-class" view.

    Returns
    -------
    pd.DataFrame with columns ['feature', 'value', 'shap_contribution'],
    sorted by absolute SHAP descending.

    Plot tip:
        For visualization, use shap.plots.waterfall(explainer.expected_value,
        shap_values_instance, x_instance).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_instance.to_frame().T)

    if isinstance(shap_values, list):
        if class_index is None:
            class_index = 0
        sv = shap_values[class_index][0]
    elif shap_values.ndim == 3:
        if class_index is None:
            sv = np.abs(shap_values[0]).sum(axis=1)
        else:
            sv = shap_values[0, :, class_index]
    else:
        sv = shap_values[0]

    df = pd.DataFrame({
        "feature": x_instance.index,
        "value": x_instance.values,
        "shap_contribution": sv,
    })
    df["abs_shap"] = df["shap_contribution"].abs()
    return df.sort_values("abs_shap", ascending=False).drop(columns="abs_shap").reset_index(drop=True)


# =============================================================================
# Section 3.7.2: Bootstrap stability (Step 2 of reliability protocol)
# =============================================================================
def bootstrap_shap_stability(X: pd.DataFrame,
                             y: pd.Series,
                             config: dict,
                             n_classes: int,
                             top_k: int = 5) -> dict:
    """
    Repeatedly resample the training set with replacement, retrain XGBoost,
    and compute the Spearman rank correlation between the Top-K SHAP rankings
    from each resample and the reference (full-data) ranking.

    Reports ρ ± 95% CI across `n_resamples`, reproducing Section 4.8.1
    (Bootstrap ρ = 0.614 in the manuscript).

    Returns
    -------
    dict with keys: spearman_per_resample, mean, ci_low, ci_high.
    """
    from .model_training import build_xgb_multiclass  # noqa: E402  (lazy import to avoid circular dependency)

    n_resamples = config["shap_validation"]["bootstrap"]["n_resamples"]
    rng = np.random.default_rng(config["shap_validation"]["bootstrap"]["random_state"])

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Reference ranking on full data
    sw_full = compute_sample_weight(class_weight="balanced", y=y_enc)
    ref_model = build_xgb_multiclass(n_classes, config)
    ref_model.fit(X, y_enc, sample_weight=sw_full)
    ref_global = compute_global_shap(ref_model, X)
    ref_top = ref_global["feature"].head(top_k).tolist()
    ref_rank_map = {f: i for i, f in enumerate(ref_top)}

    spearman_per_resample = []
    n = len(X)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X.iloc[idx].reset_index(drop=True), y_enc[idx]
        if len(np.unique(yb)) < 2:
            continue
        sw_b = compute_sample_weight(class_weight="balanced", y=yb)
        model_b = build_xgb_multiclass(n_classes, config)
        model_b.fit(Xb, yb, sample_weight=sw_b)
        global_b = compute_global_shap(model_b, Xb)
        # Get rank of each ref feature in this bootstrap's ranking
        boot_top = global_b["feature"].head(top_k).tolist()
        # Align rankings on intersection
        common = [f for f in ref_top if f in boot_top]
        if len(common) < 2:
            spearman_per_resample.append(np.nan)
            continue
        ref_ranks = [ref_rank_map[f] for f in common]
        boot_ranks = [boot_top.index(f) for f in common]
        rho, _ = spearmanr(ref_ranks, boot_ranks)
        spearman_per_resample.append(rho)

    spearman_per_resample = np.array(spearman_per_resample)
    valid = ~np.isnan(spearman_per_resample)
    ci_low, ci_high = np.percentile(spearman_per_resample[valid], [2.5, 97.5])

    return {
        "spearman_per_resample": spearman_per_resample.tolist(),
        "mean": float(np.nanmean(spearman_per_resample)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_valid_resamples": int(valid.sum()),
    }


# =============================================================================
# Section 3.7.3: Permutation Importance cross-check (Step 3)
# =============================================================================
def permutation_importance_check(model: xgb.XGBClassifier,
                                 X_test: pd.DataFrame,
                                 y_test: np.ndarray,
                                 config: dict,
                                 shap_ranking: pd.DataFrame) -> dict:
    """
    Compute Permutation Importance (sklearn) and report the Spearman rank
    correlation with the SHAP ranking, reproducing Section 4.8.2
    (Permutation ρ = 0.671, p = 0.017 in the manuscript).

    Why this validation?
        SHAP (cooperative-game-theoretic) and Permutation Importance
        (loss-increase-from-shuffling) draw on distinct information sources.
        Their consistency supports that SHAP results reflect data structure
        rather than algorithmic artifact.

    Returns
    -------
    dict with permutation_ranking, spearman_rho, spearman_p.
    """
    perm_cfg = config["shap_validation"]["permutation"]
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=perm_cfg["n_repeats"],
        random_state=perm_cfg["random_state"],
        scoring=perm_cfg["scoring"],
        n_jobs=-1,
    )

    perm_ranking = (
        pd.DataFrame({
            "feature": X_test.columns,
            "perm_importance_mean": result.importances_mean,
            "perm_importance_std": result.importances_std,
        })
        .sort_values("perm_importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Align rankings
    shap_features = shap_ranking["feature"].tolist()
    perm_features = perm_ranking["feature"].tolist()
    common = [f for f in shap_features if f in perm_features]
    shap_ranks = [shap_features.index(f) for f in common]
    perm_ranks = [perm_features.index(f) for f in common]
    rho, p = spearmanr(shap_ranks, perm_ranks)

    return {
        "permutation_ranking": perm_ranking,
        "spearman_rho": float(rho),
        "spearman_p": float(p),
    }


# =============================================================================
# Section 3.7.1: Binary vs multi-class consistency (Step 1)
# =============================================================================
def binary_multiclass_consistency(shap_multi_ranking: pd.DataFrame,
                                  shap_binary_ranking: pd.DataFrame,
                                  top_k: int = 5) -> dict:
    """
    Compare Top-K SHAP rankings from the multi-class model (Y1) and the
    binary high-risk model. Reports Spearman ρ and overlap count,
    reproducing Section 4.8.3 (Binary vs multi-class ρ = 0.700, overlap 4/5
    in the manuscript).

    Why this validation?
        The two models operate in performance regimes that differ by a factor
        of approximately three (Kappa 0.073 vs 0.216). Consistency of their
        SHAP rankings demonstrates that the SHAP findings reflect a
        data-intrinsic pattern rather than depending on the model's primary
        performance metric.

    Returns
    -------
    dict with overlap_set, overlap_count, spearman_rho, spearman_p.
    """
    multi_top = shap_multi_ranking["feature"].head(top_k).tolist()
    binary_top = shap_binary_ranking["feature"].head(top_k).tolist()
    overlap = [f for f in multi_top if f in binary_top]

    # Spearman on the common subset
    if len(overlap) >= 2:
        multi_ranks = [multi_top.index(f) for f in overlap]
        binary_ranks = [binary_top.index(f) for f in overlap]
        rho, p = spearmanr(multi_ranks, binary_ranks)
    else:
        rho, p = np.nan, np.nan

    return {
        "multi_top": multi_top,
        "binary_top": binary_top,
        "overlap_set": overlap,
        "overlap_count": len(overlap),
        "overlap_ratio": len(overlap) / top_k,
        "spearman_rho": float(rho) if not np.isnan(rho) else None,
        "spearman_p": float(p) if not np.isnan(p) else None,
    }


if __name__ == "__main__":
    print("SHAP analysis module loaded. Exposes:")
    print("  - compute_global_shap()             [Section 3.6.1 / Table 5]")
    print("  - compute_group_shap()              [Section 3.6.2]")
    print("  - explain_single_instance()         [Section 3.6.3]")
    print("  - bootstrap_shap_stability()        [Section 3.7.2 / 4.8.1]")
    print("  - permutation_importance_check()    [Section 3.7.3 / 4.8.2]")
    print("  - binary_multiclass_consistency()   [Section 3.7.1 / 4.8.3]")
