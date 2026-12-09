"""Feature engineering as a scikit-learn transformer.

Packaging the CW1 preprocessing (imputation, outlier capping, log transform,
scaling, one-hot encoding, engineered features) inside the model pipeline
means training and serving always apply exactly the same steps: no
training/serving skew, and every statistic is learned from training data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

NUMERIC = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(pd.to_numeric(out["author_date"], errors="coerce"), unit="s")
    out["commit_hour"] = ts.dt.hour.fillna(12)
    weekday = ts.dt.day_of_week.fillna(2)
    out["is_weekend"] = (weekday >= 5).astype(int)
    out["weekday"] = weekday.astype(int)
    out["is_new_file"] = (out["age"] == 0).astype(int)
    out["churn"] = out["la"] + out["ld"]
    out["churn_ratio"] = out["la"] / (out["ld"] + 1)
    out["churn_per_file"] = out["churn"] / out["nf"].clip(lower=1)
    out["fix"] = out["fix"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    return out


class CommitPreprocessor(BaseEstimator, TransformerMixin):
    """Raw commit metrics -> model-ready matrix."""

    def __init__(self, cap_quantile: float = 0.99, skew_threshold: float = 1.0):
        self.cap_quantile = cap_quantile
        self.skew_threshold = skew_threshold

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        for c in NUMERIC:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        self.medians_ = X[NUMERIC].median()
        X[NUMERIC] = X[NUMERIC].fillna(self.medians_)
        X = add_engineered(X)
        self.continuous_ = NUMERIC + ["churn", "churn_ratio", "churn_per_file"]
        self.caps_ = X[self.continuous_].quantile(self.cap_quantile)
        capped = X[self.continuous_].clip(upper=self.caps_, axis=1)
        skew = capped.skew()
        self.log_cols_ = skew[skew > self.skew_threshold].index.tolist()
        capped[self.log_cols_] = np.log1p(capped[self.log_cols_])
        self.scaler_ = StandardScaler().fit(capped)
        self.projects_ = sorted(X["project"].astype(str).unique())
        self.feature_names_ = (self.continuous_ + ["fix", "commit_hour", "is_weekend", "is_new_file"]
                               + [f"proj_{p}" for p in self.projects_]
                               + [f"wd_{d}" for d in range(7)])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Vectorised with NumPy: this runs on every API request, so it must be fast.
        n = len(X)
        num = np.column_stack([pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float) for c in NUMERIC])
        num = np.clip(num, 0, None)
        med = self.medians_[NUMERIC].to_numpy()
        num = np.where(np.isnan(num), med, num)
        col = {c: num[:, i] for i, c in enumerate(NUMERIC)}
        churn = col["la"] + col["ld"]
        cont = np.column_stack([num, churn, col["la"] / (col["ld"] + 1), churn / np.clip(col["nf"], 1, None)])
        cont = np.minimum(cont, self.caps_[self.continuous_].to_numpy())
        log_idx = [self.continuous_.index(c) for c in self.log_cols_]
        cont[:, log_idx] = np.log1p(cont[:, log_idx])
        cont = (cont - self.scaler_.mean_) / self.scaler_.scale_

        ts = pd.to_datetime(pd.to_numeric(X["author_date"], errors="coerce"), unit="s")
        hour = ts.dt.hour.fillna(12).to_numpy(dtype=float)
        weekday = ts.dt.day_of_week.fillna(2).to_numpy(dtype=int)
        fix = pd.Series(X["fix"]).astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(dtype=float)
        proj = pd.Series(X["project"]).astype(str).to_numpy()
        onehot_p = (proj[:, None] == np.array(self.projects_)[None, :]).astype(float)   # unseen -> zeros
        onehot_d = (weekday[:, None] == np.arange(7)[None, :]).astype(float)
        out = np.column_stack([cont, fix, hour / 23.0, (weekday >= 5).astype(float),
                               (col["age"] == 0).astype(float), onehot_p, onehot_d]) if n else \
            np.empty((0, len(self.feature_names_)))
        return pd.DataFrame(out, columns=self.feature_names_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)
