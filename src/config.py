"""Paths and parameters shared by every pipeline stage."""
from pathlib import Path
import os

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (PROCESSED, MODELS, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Raw columns the model receives at prediction time (what a CI job can compute
# from a commit before it is merged). commit_id/year are identifiers only.
RAW_FEATURES = ["project", "fix", "author_date", "la", "ld", "nf", "nd", "ns",
                "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]
TARGET = "buggy"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mlflow_uri() -> str:
    """Local SQLite tracking store by default; override with MLFLOW_TRACKING_URI
    (for example a hosted MLflow / Azure ML workspace) without code changes."""
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
