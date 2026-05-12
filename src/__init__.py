"""
Supplementary Material S1 — Source package.

This package implements the SHAP-based diagnostic framework reported in:
    "From Reactive Records to Proactive Indicators: An Explainable Diagnostic
     Framework for Lifecycle-Phase Near-Miss Risk in Construction"

Modules:
    data_preprocessing  — 12-predictor engineering (Section 3.2)
    model_training      — XGBoost + baselines + Optuna (Section 3.4-3.5)
    shap_analysis       — 3-tier SHAP + reliability validation (Section 3.6-3.7)
    eval_robustness     — Temporal + KOSHA external validation (Section 3.7.4-3.8)
"""

from . import data_preprocessing
from . import model_training
from . import shap_analysis
from . import eval_robustness

__all__ = [
    "data_preprocessing",
    "model_training",
    "shap_analysis",
    "eval_robustness",
]
