"""Reset generated outputs so the whole pipeline replays from scratch (used before recording the demo).

    python scripts/reset.py
    dvc repro

Deletes: processed data, models, reports, MLflow store and prediction logs.
Keeps:   code, params, raw data (DVC-tracked) and tests.
Works on Windows: clears read-only flags and retries files locked briefly by
OneDrive, antivirus or an editor.
"""
import os
import shutil
import stat
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["data/processed", "models", "reports", "mlruns", "mlartifacts", "logs", "mlflow.db"]


def _force(func, path, _exc):
    """rmtree error handler: make the path writable, wait a moment, try again."""
    os.chmod(path, stat.S_IWRITE)
    for _ in range(5):
        try:
            func(path)
            return
        except PermissionError:
            time.sleep(0.5)
    raise PermissionError(f"Still locked: {path}. Close PyCharm tabs/MLflow/uvicorn using it, "
                          "or pause OneDrive syncing, then run again.")


failed = []
for t in TARGETS:
    p = ROOT / t
    try:
        if p.is_dir():
            shutil.rmtree(p, onexc=_force)
            print("removed", t + "/")
        elif p.exists():
            os.chmod(p, stat.S_IWRITE)
            p.unlink()
            print("removed", t)
    except TypeError:                      # Python < 3.12 has onerror instead of onexc
        shutil.rmtree(p, onerror=_force)
        print("removed", t + "/")
    except PermissionError as e:
        failed.append(str(e))

if failed:
    print("\nCould not remove everything:")
    for f in failed:
        print("  -", f)
else:
    print("Reset done. Now run:  dvc repro")
