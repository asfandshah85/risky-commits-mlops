"""Reset generated outputs so the whole pipeline replays from scratch (used before recording the demo).

    python scripts/reset.py
    dvc repro

Deletes: processed data, models, reports, MLflow store and prediction logs.
Keeps:   code, params, raw data (DVC-tracked) and tests.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["data/processed", "models", "reports", "mlruns", "mlartifacts", "logs", "mlflow.db"]

for t in TARGETS:
    p = ROOT / t
    if p.is_dir():
        shutil.rmtree(p)
        print("removed", t + "/")
    elif p.exists():
        p.unlink()
        print("removed", t)
print("Reset done. Now run:  dvc repro")
