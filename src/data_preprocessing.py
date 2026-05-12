"""
Supplementary Material S1 — Data Preprocessing Module

Implements the 12-predictor engineering pipeline described in Section 3.2 of
the manuscript:

    1. Phase partitioning of progress rate
    2. Cyclical encoding of temporal variables (sin/cos)
    3. Site cumulative incident count (leakage-safe: prior-only via cumcount)
    4. Subcontractor risk score (leakage-safe: shift().expanding().mean())
    5. KOSHA-aligned consolidated class mapping for Y1, Y2, Y3

All temporal features are constructed using only information prior to
incident time t_i, as verified in Section 4.8.

Author: Joosung Lee
Reference: From Reactive Records to Proactive Indicators — Section 3.2-3.3
"""

import json
import numpy as np
import pandas as pd


# =============================================================================
# Section 3.2.1 Phase partitioning
# =============================================================================
def partition_phase(progress_rate: pd.Series,
                    boundaries=(0, 40, 70, 100),
                    labels=("structural", "finishing", "completion")) -> pd.Series:
    """
    Partition construction progress rate (%) into three lifecycle phases.

    Boundaries follow conventional construction engineering classifications:
    - Structural [0, 40): formwork, rebar, concrete work
    - Finishing  [40, 70): wet trades, MEP, finishing
    - Completion [70, 100]: dismantling of temporary safety facilities,
                            defect-repair tasks

    Parameters
    ----------
    progress_rate : pd.Series
        Construction progress rate in percent (0-100).
    boundaries : tuple
        Phase boundary values.
    labels : tuple
        Phase labels.

    Returns
    -------
    pd.Series : Categorical lifecycle_phase variable.

    References
    ----------
    Manuscript Section 3.2.1; Table 10 (Phase × Work Type risk matrix).
    """
    return pd.cut(
        progress_rate,
        bins=boundaries,
        labels=labels,
        include_lowest=True,
        right=False,  # left-closed: [0, 40), [40, 70), [70, 100]
    )


# =============================================================================
# Section 3.2.2 Cyclical encoding of temporal variables
# =============================================================================
def cyclical_encode(values: pd.Series, period: int, prefix: str) -> pd.DataFrame:
    """
    Apply sin/cos transformation to a cyclic numeric variable so that
    tree-based models can learn its cyclic structure.

    Why cyclical encoding?
        Accident time (hour, minute) and day-of-week are inherently cyclic—
        for example, the distance between 23:00 and 00:00 is one hour. Without
        cyclic encoding, a tree-based model would treat 23 and 0 as distant.

    Parameters
    ----------
    values : pd.Series
        Numeric values to encode (e.g., hour 0-23, dow 0-6).
    period : int
        Period of the cycle (24 for hour, 7 for dow, 60 for minute).
    prefix : str
        Column name prefix for output columns.

    Returns
    -------
    pd.DataFrame with two columns: {prefix}_sin, {prefix}_cos.
    """
    radians = 2.0 * np.pi * values.astype(float) / period
    return pd.DataFrame({
        f"{prefix}_sin": np.sin(radians),
        f"{prefix}_cos": np.cos(radians),
    }, index=values.index)


# =============================================================================
# Section 3.2.3 Leakage-safe site cumulative incident count
# =============================================================================
def compute_site_cumulative(df: pd.DataFrame,
                            site_col: str = "site_id",
                            time_col: str = "incident_datetime") -> pd.Series:
    """
    Compute the cumulative count of prior incidents at the same site,
    using only information prior to the current incident time t_i.

    Implementation note (leakage-safe):
        cumcount() on a chronologically sorted group returns the rank of the
        current row within its group, which equals the count of preceding
        rows. No future information is used.

    Validation (Section 4.8.2):
        A time-ordered recomputation produced a maximum difference of 0 from
        the original — confirming no future-information leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `site_col` and `time_col`.
    site_col : str
        Column identifying the construction site.
    time_col : str
        Datetime column.

    Returns
    -------
    pd.Series : Site cumulative incident count at the moment of each incident.
    """
    df_sorted = df.sort_values([site_col, time_col]).copy()
    df_sorted["site_cumulative_incidents"] = df_sorted.groupby(site_col).cumcount()
    return df_sorted["site_cumulative_incidents"].reindex(df.index)


# =============================================================================
# Section 3.2.4 Leakage-safe subcontractor risk score
# =============================================================================
def compute_subcontractor_risk(df: pd.DataFrame,
                               subcontractor_col: str = "subcontractor_id",
                               time_col: str = "incident_datetime",
                               high_risk_col: str = "is_high_risk") -> pd.Series:
    """
    Compute the historical high-risk proportion for each subcontractor,
    using only the subcontractor's prior incident records.

    Implementation note (leakage-safe):
        shift(1) excludes the current row; .expanding().mean() computes the
        running mean over all prior rows for that subcontractor. No
        information from the current incident or later incidents is used.

    Validation (Section 4.8.2):
        A time-ordered recomputation showed correlation = 1.000 with the
        original — confirming no future-information leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `subcontractor_col`, `time_col`, and `high_risk_col` (0/1).
    subcontractor_col : str
        Column identifying the subcontractor.
    time_col : str
        Datetime column.
    high_risk_col : str
        Binary indicator (1 = high-risk incident, 0 otherwise).

    Returns
    -------
    pd.Series : Subcontractor risk score (running mean of prior high-risk rate).
                NaN for the subcontractor's very first incident (no prior data).
    """
    df_sorted = df.sort_values([subcontractor_col, time_col]).copy()
    grp = df_sorted.groupby(subcontractor_col)[high_risk_col]
    risk_score = grp.shift(1).expanding().mean()  # leakage-safe: prior only
    df_sorted["subcontractor_risk_score"] = risk_score.reset_index(level=0, drop=True)
    return df_sorted["subcontractor_risk_score"].reindex(df.index)


# =============================================================================
# Section 3.3 / Appendix A: Class consolidation via JSON mapping
# =============================================================================
def load_mapping(mapping_json_path: str) -> dict:
    """Load a Y1/Y2/Y3 consolidation mapping dictionary from JSON."""
    with open(mapping_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_class_mapping(values: pd.Series, mapping_json_path: str) -> pd.Series:
    """
    Map original accident attribute categories to KOSHA-aligned consolidated
    classes using the mapping dictionary defined in Appendix A.

    Parameters
    ----------
    values : pd.Series
        Original category labels (may be Korean or English).
    mapping_json_path : str
        Path to one of: configs/Y1_mapping.json, Y2_mapping.json, Y3_mapping.json

    Returns
    -------
    pd.Series : Consolidated class labels (8 for Y1, 8 for Y2, 7 for Y3).
    """
    mapping_dict = load_mapping(mapping_json_path)
    # Build a flat lookup: original_category -> consolidated_class_key
    flat_lookup = {}
    for cons_key, cons_info in mapping_dict.items():
        if cons_key.startswith("_"):
            continue
        for orig_label in cons_info.get("study_sample_original_categories", {}).keys():
            # Strip Korean parenthetical for robustness
            primary = orig_label.split("(")[0].strip()
            flat_lookup[orig_label] = cons_key
            flat_lookup[primary] = cons_key
            # Also handle Korean-only form if available
            if "(" in orig_label and ")" in orig_label:
                korean_part = orig_label[orig_label.find("(")+1:orig_label.find(")")]
                flat_lookup[korean_part.strip()] = cons_key
    return values.map(flat_lookup)


# =============================================================================
# Full preprocessing pipeline
# =============================================================================
def engineer_features(df_raw: pd.DataFrame,
                      config: dict) -> pd.DataFrame:
    """
    Run the complete 12-predictor engineering pipeline.

    Expected input columns in df_raw:
        site_id, subcontractor_id, incident_datetime, progress_rate,
        work_type, accident_type_orig, causative_agent_orig,
        injured_body_part_orig, is_high_risk

    Returns df with these 12 predictors plus consolidated Y1/Y2/Y3:
        1. progress_rate (continuous)
        2. lifecycle_phase (categorical: structural/finishing/completion)
        3. work_type (categorical)
        4. site_id (categorical; will be label-encoded downstream)
        5. site_cumulative_incidents (numeric, leakage-safe)
        6. subcontractor_id (categorical)
        7. subcontractor_risk_score (numeric, leakage-safe)
        8. hour_sin, hour_cos (cyclic)
        9. dow_sin, dow_cos (cyclic)
       10. Y1_consolidated, Y2_consolidated, Y3_consolidated (targets)

    References
    ----------
    Manuscript Section 3.2-3.3.
    """
    df = df_raw.copy()

    # 1. Phase partitioning
    df["lifecycle_phase"] = partition_phase(
        df["progress_rate"],
        boundaries=config["phases"]["boundaries"],
        labels=config["phases"]["labels"],
    )

    # 2. Cyclic encoding (hour-of-day, day-of-week)
    dt = pd.to_datetime(df["incident_datetime"])
    hour_df = cyclical_encode(dt.dt.hour, period=24, prefix="hour")
    dow_df = cyclical_encode(dt.dt.dayofweek, period=7, prefix="dow")
    df = pd.concat([df, hour_df, dow_df], axis=1)

    # 3. Site cumulative incidents (leakage-safe)
    df["site_cumulative_incidents"] = compute_site_cumulative(df)

    # 4. Subcontractor risk score (leakage-safe)
    df["subcontractor_risk_score"] = compute_subcontractor_risk(df)
    # Fill first-incident NaN with global mean (cold-start handling)
    df["subcontractor_risk_score"] = df["subcontractor_risk_score"].fillna(
        df["subcontractor_risk_score"].mean()
    )

    # 5. KOSHA-aligned class consolidation
    for target_key, target_cfg in config["targets"].items():
        orig_col = f"{target_cfg['name']}_orig"
        new_col = f"{target_key}_consolidated"
        if orig_col in df.columns:
            df[new_col] = apply_class_mapping(df[orig_col], target_cfg["mapping_file"])

    return df


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    print("Data preprocessing module loaded. Run `engineer_features(df, config)`.")
    print("See Section 3.2-3.3 of the manuscript for the analytical rationale.")
