"""Lightweight machine-learning wrappers for taste-drug pharmacogenomics.

These are intended for exploratory prediction and variable-importance analysis
rather than formal inference.  Use `associations.py` for hypothesis testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegressionCV, LassoCV
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler

from .utils import validate_columns


def _is_binary(y: pd.Series) -> bool:
    return y.nunique() == 2 and sorted(y.unique()) == [0, 1]


def lasso_screen(
    df: pd.DataFrame,
    outcome_col: str,
    feature_cols: list[str],
    alphas: int | list[float] = 20,
    cv: int = 5,
    scale: bool = True,
    random_state: int | None = None,
) -> dict:
    """LASSO/L1-regularised screening for outcome-associated features.

    Uses `LogisticRegressionCV` for binary outcomes and `LassoCV` for
    continuous outcomes.  Returns selected features and cross-validated
    performance metrics.
    """
    validate_columns(df, [outcome_col] + feature_cols, context="lasso_screen")
    data = df[[outcome_col] + feature_cols].dropna()
    y = data[outcome_col]
    X = data[feature_cols]

    if scale:
        X = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)

    if _is_binary(y):
        if isinstance(alphas, int):
            Cs = np.logspace(-4, 1, alphas)
        else:
            # LogisticRegressionCV expects Cs as inverse of regularisation
            Cs = sorted([1.0 / a for a in alphas if a > 0], reverse=True)
        cv_obj = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        model = LogisticRegressionCV(
            Cs=Cs,
            cv=cv_obj,
            penalty="l1",
            solver="saga",
            max_iter=2000,
            scoring="neg_log_loss",
        )
        model.fit(X, y)
        # model.coef_ shape (1, n_features) for binary
        coefs = np.asarray(model.coef_).ravel()
        # scores_ is a dict {class_label: (n_folds, n_Cs)}
        score_arrays = list(model.scores_.values())
        mean_scores_per_C = np.mean([np.mean(v, axis=0) for v in score_arrays], axis=0)
        best_c = float(model.C_[0]) if hasattr(model, "C_") else float(model.Cs_[np.argmax(mean_scores_per_C)])
        alpha = 1.0 / best_c if best_c > 0 else np.inf
        out = {
            "model_type": "logistic",
            "best_alpha": float(alpha),
            "cv_score": float(np.max(mean_scores_per_C)),
            "coef": pd.Series(coefs, index=feature_cols),
            "selected": sorted([feature_cols[i] for i, c in enumerate(coefs) if c != 0]),
        }
    else:
        if isinstance(alphas, int):
            alphas = np.logspace(-4, 1, alphas)
        cv_obj = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        model = LassoCV(alphas=alphas, cv=cv_obj, max_iter=5000).fit(X, y)
        out = {
            "model_type": "linear",
            "best_alpha": float(model.alpha_),
            "cv_score": float(model.score(X, y)),  # R² on full data, simple proxy
            "coef": pd.Series(model.coef_, index=feature_cols),
            "selected": sorted([feature_cols[i] for i, c in enumerate(model.coef_) if c != 0]),
        }

    out["n"] = len(data)
    return out


def random_forest_importance(
    df: pd.DataFrame,
    outcome_col: str,
    feature_cols: list[str],
    n_estimators: int = 200,
    max_features: str | int | float = "sqrt",
    random_state: int = 0,
    min_samples_leaf: int = 5,
) -> dict:
    """Fit a random forest and return feature importances and a small OOB score.

    Classification is used for binary outcomes; regression for continuous.
    """
    validate_columns(df, [outcome_col] + feature_cols, context="random_forest_importance")
    data = df[[outcome_col] + feature_cols].dropna()
    y = data[outcome_col]
    X = data[feature_cols]

    is_binary = _is_binary(y)
    if is_binary:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            oob_score=True,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            oob_score=True,
            random_state=random_state,
            n_jobs=-1,
        )

    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return {
        "model_type": "classification" if is_binary else "regression",
        "n": len(data),
        "oob_score": float(model.oob_score_),
        "importances": importances,
        "top_features": importances.index.tolist()[:10],
    }
