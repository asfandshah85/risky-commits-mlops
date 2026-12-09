"""Feature tests: the preprocessing is deterministic, leak-free and robust to bad input."""
import numpy as np
import pandas as pd

from src.config import RAW_FEATURES
from src.features import CommitPreprocessor


def fitted(df):
    return CommitPreprocessor().fit(df[RAW_FEATURES])


def test_output_has_fixed_columns_and_no_missing(raw_sample):
    prep = fitted(raw_sample)
    out = prep.transform(raw_sample[RAW_FEATURES])
    assert list(out.columns) == prep.feature_names_
    assert not out.isna().any().any()


def test_missing_values_are_imputed(raw_sample):
    prep = fitted(raw_sample)
    x = raw_sample[RAW_FEATURES].head(5).copy()
    x[["ent", "aexp", "age", "ndev"]] = np.nan
    assert not prep.transform(x).isna().any().any()


def test_unseen_project_gets_no_project_flag(raw_sample):
    prep = fitted(raw_sample)
    x = raw_sample[RAW_FEATURES].head(1).copy()
    x["project"] = "apache/brand-new"
    proj_cols = [c for c in prep.feature_names_ if c.startswith("proj_")]
    assert prep.transform(x)[proj_cols].sum(axis=1).iloc[0] == 0


def test_statistics_learned_from_training_data_only(raw_sample):
    train, other = raw_sample.iloc[:500], raw_sample.iloc[500:]
    prep = fitted(train)
    medians = prep.medians_.copy()
    prep.transform(other[RAW_FEATURES])
    pd.testing.assert_series_equal(prep.medians_, medians)
    assert np.allclose(prep.medians_, train[prep.medians_.index].median())


def test_outliers_are_capped(raw_sample):
    prep = fitted(raw_sample)
    x = raw_sample[RAW_FEATURES].head(2).copy()
    x.loc[x.index[0], "la"] = 10_000_000
    out = prep.transform(x)
    cap_scaled = prep.transform(x.assign(la=prep.caps_["la"]))["la"].iloc[0]
    assert np.isclose(out["la"].iloc[0], cap_scaled)


def test_engineered_features_present(raw_sample):
    prep = fitted(raw_sample)
    for col in ("churn", "churn_ratio", "churn_per_file", "commit_hour", "is_weekend", "is_new_file"):
        assert col in prep.feature_names_
