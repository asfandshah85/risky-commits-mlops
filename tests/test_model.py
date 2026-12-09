"""Model tests on the deployed champion: performance, behaviour and speed.

These complement the evaluate-stage gate: the gate decides promotion, these
re-check the promoted artefact in CI before the Docker image is built.
"""
import time

import numpy as np
import pandas as pd
import pytest

from src import metrics
from src.config import PROCESSED, RAW_FEATURES, TARGET, load_params
from src.predict import predict

G = load_params()["gate"]


@pytest.fixture(scope="module")
def test_year():
    f = PROCESSED / "test.csv"
    if not f.exists():
        pytest.skip("processed data missing - run `dvc repro` first")
    return pd.read_csv(f)


def test_meets_minimum_quality(champion, test_year):
    proba, pred, _ = predict(champion, test_year)
    m = metrics.compute(test_year[TARGET], proba, 0.5)
    assert m["pr_auc"] >= G["min_pr_auc"]
    assert m["roc_auc"] >= G["min_roc_auc"]
    assert pred[test_year[TARGET] == 1].mean() >= G["min_recall"]


def test_beats_trivial_baseline(champion, test_year):
    """Must beat the 'flag everything / random' baseline whose PR-AUC equals the bug rate."""
    proba, _, _ = predict(champion, test_year)
    assert metrics.compute(test_year[TARGET], proba, 0.5)["pr_auc"] > test_year[TARGET].mean() + 0.2


def test_deterministic(champion, test_year):
    x = test_year.head(50)
    assert np.array_equal(predict(champion, x)[0], predict(champion, x)[0])


def test_bigger_change_is_not_less_risky(champion, test_year):
    """Directional expectation: multiplying a commit's size should raise average risk."""
    x = test_year.sample(500, random_state=0)
    big = x.copy()
    big[["la", "ld", "nf", "nd"]] = big[["la", "ld", "nf", "nd"]] * 5
    big["ent"] = np.minimum(big["ent"] * 1.5, np.log2(big["nf"].clip(lower=1)))
    assert predict(champion, big)[0].mean() > predict(champion, x)[0].mean()


def test_robust_to_missing_values(champion, test_year):
    x = test_year.head(20).copy()
    x[["ent", "aexp", "age", "ndev"]] = np.nan
    proba = predict(champion, x)[0]
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()


def test_latency_budget(champion, test_year):
    """A CI check must not slow the pipeline: 1,000 commits scored in under 2 seconds."""
    x = test_year.head(1000)[RAW_FEATURES]
    t0 = time.perf_counter()
    champion["pipeline"].predict_proba(x)
    assert time.perf_counter() - t0 < 2.0
