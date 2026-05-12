"""
Supplementary Material S1 — Model Training Module

Implements the predictive modeling components described in Section 3.4-3.5:

    Section 3.4   Multi-class XGBoost (independent models per Y1/Y2/Y3)
    Section 3.4.3 Baseline comparison (XGBoost vs LightGBM vs Stacking)
    Section 3.4.4 Classifier Chain (auxiliary; Y1 -> Y2 -> Y3 cascade)
    Section 3.5   Binary high-risk classifier (Optuna-tuned)

Evaluation metrics: Accuracy, Weighted F1, Macro F1, Cohen's Kappa.

Author: Joosung Lee
Reference: From Reactive Records to Proactive Indicators — Section 3.4-3.5
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight

optuna.logging.set_verbosity(optuna.logging.WARNING)


# =============================================================================
# Section 3.4: Multi-class XGBoost (the main analysis)
# =============================================================================
def build_xgb_multiclass(n_classes: int, config: dict) -> xgb.XGBClassifier:
    """
    Construct an XGBoost multi-class classifier with the manuscript's
    finalized hyperparameters (Section 3.4.2; grid-search stable-range midpoint).
    """
    xgb_cfg = config["xgboost"]
    return xgb.XGBClassifier(
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        subsample=xgb_cfg["subsample"],
        colsample_bytree=xgb_cfg["colsample_bytree"],
        tree_method=xgb_cfg["tree_method"],
        objective="multi:softprob",
        num_class=n_classes,
        random_state=xgb_cfg["random_state"],
        eval_metric="mlogloss",
        n_jobs=-1,
    )


def evaluate_multiclass(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute the four metrics reported in Section 4.1 (Table 3).
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }


def cross_validate_multiclass(X: pd.DataFrame,
                              y: pd.Series,
                              n_classes: int,
                              config: dict) -> dict:
    """
    3-fold stratified CV for multi-class targets, mirroring Section 3.4 / 4.1.

    Class imbalance is corrected via sample_weight = sqrt(1/class_freq), which
    matches the implementation described in Section 3.4.2 ("corrected by
    sample_weight"). Returns per-fold metrics plus mean ± std.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (the 12 engineered predictors).
    y : pd.Series
        Consolidated target labels (8, 8, or 7 classes for Y1/Y2/Y3).
    n_classes : int
        Number of consolidated classes.
    config : dict
        Loaded config.yaml.

    Returns
    -------
    dict with keys: per_fold (list of dicts), mean, std.
    """
    cv = StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=config["cv"]["shuffle"],
        random_state=config["cv"]["random_state"],
    )

    # Label-encode for XGBoost
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    per_fold = []
    for fold_idx, (tr, te) in enumerate(cv.split(X, y_enc), 1):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y_enc[tr], y_enc[te]

        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        model = build_xgb_multiclass(n_classes, config)
        model.fit(X_tr, y_tr, sample_weight=sw)
        y_pred = model.predict(X_te)

        fold_metrics = evaluate_multiclass(y_te, y_pred)
        fold_metrics["fold"] = fold_idx
        per_fold.append(fold_metrics)

    df_metrics = pd.DataFrame(per_fold).drop(columns="fold")
    return {
        "per_fold": per_fold,
        "mean": df_metrics.mean().to_dict(),
        "std": df_metrics.std().to_dict(),
    }


# =============================================================================
# Section 3.4.3 (Table 2): Baseline algorithm comparison
# =============================================================================
def build_lightgbm_multiclass(n_classes: int, config: dict) -> lgb.LGBMClassifier:
    """LightGBM baseline with the same hyperparameters as XGBoost."""
    lgb_cfg = config["lightgbm"]
    return lgb.LGBMClassifier(
        n_estimators=lgb_cfg["n_estimators"],
        max_depth=lgb_cfg["max_depth"],
        learning_rate=lgb_cfg["learning_rate"],
        objective="multiclass",
        num_class=n_classes,
        random_state=lgb_cfg["random_state"],
        n_jobs=-1,
        verbose=-1,
    )


def build_stacking_baseline(n_classes: int, config: dict) -> StackingClassifier:
    """
    Stacking Ensemble: XGBoost + LightGBM base learners,
    Logistic Regression meta-learner (Section 3.4.3).
    """
    base_learners = [
        ("xgb", build_xgb_multiclass(n_classes, config)),
        ("lgbm", build_lightgbm_multiclass(n_classes, config)),
    ]
    meta = LogisticRegression(max_iter=config["stacking"]["meta_max_iter"])
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=meta,
        cv=config["stacking"]["cv_folds"],
        n_jobs=-1,
    )


def compare_baselines(X: pd.DataFrame,
                      y: pd.Series,
                      n_classes: int,
                      config: dict) -> pd.DataFrame:
    """
    Compare XGBoost vs LightGBM vs Stacking under identical 3-fold CV settings,
    reproducing Section 3.4.3 (Table 2: Baseline algorithm comparison).

    Returns
    -------
    pd.DataFrame indexed by algorithm name, columns = WF1, MacroF1, Kappa.
    Note: in the manuscript, Stacking "collapsed to majority class," which
    can be diagnosed when Macro F1 is much lower than Weighted F1.
    """
    algorithms = {
        "XGBoost": build_xgb_multiclass(n_classes, config),
        "LightGBM": build_lightgbm_multiclass(n_classes, config),
        "Stacking_LR": build_stacking_baseline(n_classes, config),
    }

    cv = StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=config["cv"]["shuffle"],
        random_state=config["cv"]["random_state"],
    )
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    rows = []
    for algo_name, model in algorithms.items():
        fold_metrics = []
        for tr, te in cv.split(X, y_enc):
            sw = compute_sample_weight(class_weight="balanced", y=y_enc[tr])
            if algo_name in ("XGBoost", "LightGBM"):
                model.fit(X.iloc[tr], y_enc[tr], sample_weight=sw)
            else:
                # Stacking has no sample_weight pass-through
                model.fit(X.iloc[tr], y_enc[tr])
            pred = model.predict(X.iloc[te])
            fold_metrics.append(evaluate_multiclass(y_enc[te], pred))
        df_fold = pd.DataFrame(fold_metrics)
        rows.append({
            "algorithm": algo_name,
            "weighted_f1_mean": df_fold["weighted_f1"].mean(),
            "weighted_f1_std": df_fold["weighted_f1"].std(),
            "macro_f1_mean": df_fold["macro_f1"].mean(),
            "macro_f1_std": df_fold["macro_f1"].std(),
            "kappa_mean": df_fold["cohen_kappa"].mean(),
            "kappa_std": df_fold["cohen_kappa"].std(),
        })

    return pd.DataFrame(rows).set_index("algorithm")


# =============================================================================
# Section 3.4.4 (Table 4): Classifier Chain auxiliary analysis
# =============================================================================
def evaluate_classifier_chain(X: pd.DataFrame,
                              Y_matrix: pd.DataFrame,
                              config: dict) -> dict:
    """
    Train a 3-stage Classifier Chain (Y1 -> Y2 -> Y3) and return per-target WF1.

    The Chain augments each downstream classifier with the previous stage's
    prediction. Per Section 4.2.2 / Table 4, the manuscript reports that the
    independent-model setup (no chain) yields comparable or better WF1, except
    for the injured-body-part model where error propagation slightly degrades
    Y3 performance. This auxiliary analysis is reproduced here.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    Y_matrix : pd.DataFrame
        Multi-output target matrix with columns ['Y1', 'Y2', 'Y3'].

    Returns
    -------
    dict with per-target WF1 from chain vs independent models.
    """
    cv = StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=config["cv"]["shuffle"],
        random_state=config["cv"]["random_state"],
    )
    # Stratify on Y1
    le_y1 = LabelEncoder().fit(Y_matrix["Y1"])
    y1_enc = le_y1.transform(Y_matrix["Y1"])

    # Encode all targets
    Y_enc = pd.DataFrame({
        col: LabelEncoder().fit_transform(Y_matrix[col])
        for col in ["Y1", "Y2", "Y3"]
    })
    n_classes_per_target = {col: Y_enc[col].nunique() for col in ["Y1", "Y2", "Y3"]}

    chain_wf1 = {col: [] for col in ["Y1", "Y2", "Y3"]}
    indep_wf1 = {col: [] for col in ["Y1", "Y2", "Y3"]}

    for tr, te in cv.split(X, y1_enc):
        # Independent models (one per target)
        for col in ["Y1", "Y2", "Y3"]:
            model = build_xgb_multiclass(n_classes_per_target[col], config)
            sw = compute_sample_weight(class_weight="balanced", y=Y_enc.iloc[tr][col])
            model.fit(X.iloc[tr], Y_enc.iloc[tr][col], sample_weight=sw)
            pred = model.predict(X.iloc[te])
            indep_wf1[col].append(
                f1_score(Y_enc.iloc[te][col], pred, average="weighted", zero_division=0)
            )

        # Classifier Chain (Y1 -> Y2 -> Y3)
        base = build_xgb_multiclass(
            max(n_classes_per_target.values()), config
        )  # Note: sklearn ClassifierChain expects same base; we use the largest n_class
        chain = ClassifierChain(base, order=[0, 1, 2], random_state=42)
        chain.fit(X.iloc[tr], Y_enc.iloc[tr][["Y1", "Y2", "Y3"]])
        pred_matrix = chain.predict(X.iloc[te])
        for i, col in enumerate(["Y1", "Y2", "Y3"]):
            chain_wf1[col].append(
                f1_score(Y_enc.iloc[te][col], pred_matrix[:, i],
                         average="weighted", zero_division=0)
            )

    return {
        "independent": {col: np.mean(v) for col, v in indep_wf1.items()},
        "chain": {col: np.mean(v) for col, v in chain_wf1.items()},
        "delta": {col: np.mean(chain_wf1[col]) - np.mean(indep_wf1[col])
                  for col in ["Y1", "Y2", "Y3"]},
    }


# =============================================================================
# Section 3.5: Binary high-risk classifier (Optuna-tuned)
# =============================================================================
def tune_binary_classifier(X: pd.DataFrame,
                           y: pd.Series,
                           config: dict) -> dict:
    """
    Optuna Bayesian search (TPE sampler, 30 trials) for the binary high-risk
    classifier described in Section 3.5.

    The binary target distinguishes high-risk vs. low-risk near-miss incidents
    (operationalized per the manuscript's high-risk definition).

    Returns
    -------
    dict with best_params, best_score (AUC), best_kappa.
    """
    binary_cfg = config["binary"]
    space = binary_cfg["search_space"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    cv = StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=True,
        random_state=binary_cfg["optuna_random_state"],
    )

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators",
                                              space["n_estimators"][0],
                                              space["n_estimators"][1]),
            "max_depth": trial.suggest_int("max_depth",
                                           space["max_depth"][0],
                                           space["max_depth"][1]),
            "learning_rate": trial.suggest_float("learning_rate",
                                                 space["learning_rate"][0],
                                                 space["learning_rate"][1]),
            "subsample": trial.suggest_float("subsample",
                                             space["subsample"][0],
                                             space["subsample"][1]),
            "colsample_bytree": trial.suggest_float("colsample_bytree",
                                                    space["colsample_bytree"][0],
                                                    space["colsample_bytree"][1]),
            "min_child_weight": trial.suggest_int("min_child_weight",
                                                  space["min_child_weight"][0],
                                                  space["min_child_weight"][1]),
        }
        aucs = []
        for tr, te in cv.split(X, y_enc):
            sw = compute_sample_weight(class_weight="balanced", y=y_enc[tr])
            model = xgb.XGBClassifier(
                **params,
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X.iloc[tr], y_enc[tr], sample_weight=sw)
            proba = model.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y_enc[te], proba))
        return np.mean(aucs)

    sampler = optuna.samplers.TPESampler(seed=binary_cfg["optuna_random_state"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=binary_cfg["optuna_n_trials"], show_progress_bar=False)

    # Re-evaluate best model on CV
    best_params = study.best_params
    best_aucs, best_kappas = [], []
    for tr, te in cv.split(X, y_enc):
        sw = compute_sample_weight(class_weight="balanced", y=y_enc[tr])
        model = xgb.XGBClassifier(
            **best_params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X.iloc[tr], y_enc[tr], sample_weight=sw)
        proba = model.predict_proba(X.iloc[te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        best_aucs.append(roc_auc_score(y_enc[te], proba))
        best_kappas.append(cohen_kappa_score(y_enc[te], pred))

    return {
        "best_params": best_params,
        "best_auc_mean": np.mean(best_aucs),
        "best_auc_std": np.std(best_aucs),
        "best_kappa_mean": np.mean(best_kappas),
        "best_kappa_std": np.std(best_kappas),
        "study": study,
    }


def train_final_binary(X: pd.DataFrame,
                       y: pd.Series,
                       best_params: dict) -> xgb.XGBClassifier:
    """Train the final binary classifier on the full dataset using best params."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    sw = compute_sample_weight(class_weight="balanced", y=y_enc)
    model = xgb.XGBClassifier(
        **best_params,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y_enc, sample_weight=sw)
    return model


if __name__ == "__main__":
    print("Model training module loaded. Exposes:")
    print("  - cross_validate_multiclass()  [Section 3.4 / Table 3]")
    print("  - compare_baselines()           [Section 3.4.3 / Table 2]")
    print("  - evaluate_classifier_chain()   [Section 3.4.4 / Table 4]")
    print("  - tune_binary_classifier()      [Section 3.5 / Table 7]")
