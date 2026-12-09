"""Turn probabilities into decisions. Shared by evaluation, monitoring and the API
so that every part of the system applies exactly the same decision rule."""
import numpy as np
import pandas as pd

from src.config import RAW_FEATURES


def thresholds_for(bundle: dict, projects) -> np.ndarray:
    per_proj = bundle.get("project_thresholds") or {}
    use = bundle.get("use_project_thresholds", False)
    return np.array([per_proj.get(p, bundle["threshold"]) if use else bundle["threshold"]
                     for p in pd.Series(projects).astype(str).str.lower()])


def predict(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proba = bundle["pipeline"].predict_proba(df[RAW_FEATURES])[:, 1]
    thr = thresholds_for(bundle, df["project"])
    return proba, (proba >= thr).astype(int), thr


def tune_project_thresholds(projects, y, proba, target_recall: float,
                            min_rows: int = 150, min_pos: int = 20) -> dict:
    """For each project with enough validation data, pick the highest threshold
    that still reaches the target recall (keeps false alarms as low as possible)."""
    out = {}
    df = pd.DataFrame({"p": pd.Series(projects).astype(str).str.lower().values,
                       "y": np.asarray(y), "s": np.asarray(proba)})
    for proj, g in df.groupby("p"):
        if len(g) < min_rows or g["y"].sum() < min_pos:
            continue
        for t in np.linspace(0.95, 0.05, 91):
            if ((g["s"] >= t) & (g["y"] == 1)).sum() / g["y"].sum() >= target_recall:
                out[proj] = round(float(t), 2)
                break
    return out
