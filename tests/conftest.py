"""Shared fixtures. Unit tests use a 1,000-row sample committed to the repo, so
they run in CI in seconds without the full dataset; model tests use the real
champion when the pipeline has been run (they are skipped otherwise)."""
import os
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RAW_FEATURES
from src.features import CommitPreprocessor

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "data" / "sample_commits.csv"
CHAMPION = ROOT / "models" / "champion" / "model.joblib"


@pytest.fixture(scope="session")
def raw_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, raw_sample):
    """A small model trained on the sample, so API tests never depend on the full pipeline."""
    d = tmp_path_factory.mktemp("model")
    pipe = Pipeline([("prep", CommitPreprocessor()),
                     ("clf", HistGradientBoostingClassifier(max_iter=30, random_state=0))])
    pipe.fit(raw_sample[RAW_FEATURES], raw_sample["buggy"].astype(int))
    joblib.dump({"pipeline": pipe, "threshold": 0.5, "name": "test-model", "run_id": "test",
                 "project_thresholds": {}, "use_project_thresholds": False}, d / "model.joblib")
    (d / "meta.json").write_text('{"name": "test-model", "registry_version": "test"}')
    return d


@pytest.fixture(scope="session")
def api_client(tiny_model_dir, tmp_path_factory):
    os.environ["MODEL_DIR"] = str(tiny_model_dir)
    os.environ["PREDICTION_LOG"] = str(tmp_path_factory.mktemp("logs") / "predictions.jsonl")
    import importlib
    import serve.app as app_module
    importlib.reload(app_module)
    from fastapi.testclient import TestClient
    with TestClient(app_module.app) as client:
        yield client


@pytest.fixture(scope="session")
def champion():
    if not CHAMPION.exists():
        pytest.skip("champion model not built yet - run `dvc repro` first")
    return joblib.load(CHAMPION)
