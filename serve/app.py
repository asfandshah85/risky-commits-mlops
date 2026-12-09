"""Risky-commit scoring service.

A CI/CD job (for example a GitHub Actions step on every pull request) posts a
commit's metrics and gets back a risk score and whether to flag it for extra
review. The service is stateless, so it scales horizontally behind a load
balancer (see docker-compose.yml) or on a managed container platform.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.data_validation import validate_request
from src.predict import thresholds_for

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "champion"))
LOG_FILE = Path(os.environ.get("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))

_state = {"bundle": None, "meta": {}, "requests": 0, "flagged": 0, "latency_ms_total": 0.0}
_lock = threading.Lock()


class Commit(BaseModel):
    project: str = Field(..., examples=["apache/kafka"])
    fix: bool = Field(False, description="Is the commit a bug fix?")
    author_date: int = Field(..., description="Unix timestamp of the commit", examples=[1546300800])
    la: float = Field(..., ge=0, description="Lines added", examples=[420])
    ld: float = Field(..., ge=0, description="Lines deleted", examples=[35])
    nf: float = Field(..., ge=1, description="Files touched", examples=[9])
    nd: float = Field(1, ge=1, description="Directories touched")
    ns: float = Field(1, ge=1, description="Subsystems touched")
    ent: float | None = Field(None, ge=0, description="Change entropy")
    ndev: float | None = Field(None, ge=0)
    age: float | None = Field(None, ge=0)
    nuc: float | None = Field(None, ge=0)
    aexp: float | None = Field(None, ge=0, description="Author experience (commits)")
    arexp: float | None = Field(None, ge=0)
    asexp: float | None = Field(None, ge=0)


class Prediction(BaseModel):
    risk_score: float
    flag_for_review: bool
    risk_level: str
    threshold: float
    model: str
    model_version: str | int


def load_model():
    bundle = joblib.load(MODEL_DIR / "model.joblib")
    meta_file = MODEL_DIR / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    with _lock:
        _state["bundle"], _state["meta"] = bundle, meta
    return meta


@asynccontextmanager
async def lifespan(_app):
    load_model()
    yield


app = FastAPI(title="Risky Commit Predictor", version="1.0.0", lifespan=lifespan,
              description="Predicts whether a commit will introduce a bug, before it is merged.")


def _score(records: list[dict]) -> list[Prediction]:
    bundle, meta = _state["bundle"], _state["meta"]
    if bundle is None:
        raise HTTPException(503, "model not loaded")
    df = pd.DataFrame(records)
    proba = bundle["pipeline"].predict_proba(df)[:, 1]
    thr = thresholds_for(bundle, df["project"])
    out = []
    for p, t in zip(proba, thr, strict=True):
        level = "high" if p >= t else ("medium" if p >= 0.6 * t else "low")
        out.append(Prediction(risk_score=round(float(p), 4), flag_for_review=bool(p >= t), risk_level=level,
                              threshold=round(float(t), 2), model=bundle["name"],
                              model_version=meta.get("registry_version", "local")))
    return out


def _log(records, preds, ms):
    with _lock:
        _state["requests"] += len(records)
        _state["flagged"] += sum(p.flag_for_review for p in preds)
        _state["latency_ms_total"] += ms
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        for r, p in zip(records, preds, strict=True):
            fh.write(json.dumps({"ts": ts, "input": r, "output": p.model_dump()}) + "\n")


def _check(records):
    for i, r in enumerate(records):
        problems = validate_request(r)
        if problems:
            raise HTTPException(422, f"record {i}: " + "; ".join(problems))


@app.get("/health")
def health():
    return {"status": "ok" if _state["bundle"] is not None else "loading",
            "model": _state["meta"].get("name"), "version": _state["meta"].get("registry_version")}


@app.get("/model")
def model_info():
    m = _state["meta"]
    return {k: m.get(k) for k in ("name", "registry_version", "run_id", "threshold", "per_project_thresholds",
                                  "test_metrics", "evaluated_on", "promoted_at", "reason")}


@app.post("/predict", response_model=Prediction)
def predict_one(commit: Commit):
    rec = commit.model_dump()
    _check([rec])
    t0 = time.perf_counter()
    pred = _score([rec])
    _log([rec], pred, (time.perf_counter() - t0) * 1000)
    return pred[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(commits: list[Commit]):
    if not commits or len(commits) > 1000:
        raise HTTPException(422, "send between 1 and 1000 commits")
    recs = [c.model_dump() for c in commits]
    _check(recs)
    t0 = time.perf_counter()
    preds = _score(recs)
    _log(recs, preds, (time.perf_counter() - t0) * 1000)
    return preds


@app.post("/reload")
def reload_model():
    """Pick up a newly promoted champion without restarting (used after retraining)."""
    meta = load_model()
    return {"reloaded": True, "model": meta.get("name"), "version": meta.get("registry_version")}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    n = max(_state["requests"], 1)
    return (f"# HELP predictions_total Commits scored\npredictions_total {_state['requests']}\n"
            f"# HELP flagged_total Commits flagged for review\nflagged_total {_state['flagged']}\n"
            f"flag_rate {_state['flagged'] / n:.4f}\n"
            f"avg_latency_ms {_state['latency_ms_total'] / n:.3f}\n"
            f"model_version {json.dumps(str(_state['meta'].get('registry_version')))}\n")
