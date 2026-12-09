"""Stage 3 - evaluate: quality gate on the held-out test year, then promote.

The candidate must pass three kinds of test before it can be deployed:
  1. Absolute thresholds   - minimum PR-AUC, ROC-AUC and recall (params.yaml: gate)
  2. Regression test       - not worse than the current champion by > max_regression
  3. Fairness test         - no project's recall trails overall recall by > max_project_recall_gap
If all pass, the candidate becomes the champion (copied to models/champion and
given the 'champion' alias in the MLflow Model Registry). If any fail, the
champion stays as it is and, with --strict, the stage exits non-zero so the
CI/CD workflow stops before deployment.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import ConfusionMatrixDisplay

from src import metrics
from src.predict import predict
from src.config import FIGURES, MODELS, PROCESSED, REPORTS, TARGET, load_params, mlflow_uri


def score(bundle: dict, df: pd.DataFrame):
    proba, pred, thr = predict(bundle, df)
    m = metrics.compute(df[TARGET], proba, 0.5, churn=df["la"] + df["ld"])
    # threshold-dependent metrics recomputed with the bundle's (possibly per-project) thresholds
    from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score
    y = df[TARGET]
    m.update({"precision": round(precision_score(y, pred, zero_division=0), 4),
              "recall": round(recall_score(y, pred, zero_division=0), 4),
              "f1": round(f1_score(y, pred, zero_division=0), 4),
              "mcc": round(matthews_corrcoef(y, pred), 4),
              "positive_rate_predicted": round(float(pred.mean()), 4)})
    return m, proba, pred


def per_project(df: pd.DataFrame, pred, min_rows: int) -> pd.DataFrame:
    d = df.assign(pred=pred)
    rows = []
    for proj, g in d.groupby("project"):
        pos = g[g[TARGET] == 1]
        rows.append({"project": proj.replace("apache/", ""), "rows": len(g),
                     "bug_rate": round(g[TARGET].mean(), 3),
                     "recall": round(pos["pred"].mean(), 3) if len(pos) else None,
                     "false_alarm_rate": round(g[g[TARGET] == 0]["pred"].mean(), 3),
                     "eligible": len(g) >= min_rows and len(pos) >= 20})
    return pd.DataFrame(rows).sort_values("rows", ascending=False)


def run_gate(cand: dict, champ: dict | None, fair: pd.DataFrame, G: dict) -> list[dict]:
    checks = [
        {"check": "PR-AUC >= min", "value": cand["pr_auc"], "limit": G["min_pr_auc"],
         "passed": cand["pr_auc"] >= G["min_pr_auc"]},
        {"check": "ROC-AUC >= min", "value": cand["roc_auc"], "limit": G["min_roc_auc"],
         "passed": cand["roc_auc"] >= G["min_roc_auc"]},
        {"check": "Recall >= min", "value": cand["recall"], "limit": G["min_recall"],
         "passed": cand["recall"] >= G["min_recall"]},
    ]
    if champ is not None:
        for k in ("pr_auc", "roc_auc", "f1"):
            checks.append({"check": f"No regression vs champion ({k})", "value": cand[k],
                           "limit": round(champ[k] - G["max_regression"], 4),
                           "passed": cand[k] >= champ[k] - G["max_regression"]})
    elig = fair[fair["eligible"]]
    worst = elig.loc[elig["recall"].idxmin()] if len(elig) else None
    if worst is not None:
        gap = round(cand["recall"] - worst["recall"], 4)
        checks.append({"check": f"Fairness: worst project recall gap ({worst['project']})", "value": gap,
                       "limit": G["max_project_recall_gap"], "passed": gap <= G["max_project_recall_gap"]})
    for c in checks:                      # numpy bools would serialise as the string "False"
        c["passed"] = bool(c["passed"])
        c["value"] = float(c["value"])
    return checks


def plots(test, pred, fair, fair_before=None):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_predictions(test[TARGET], pred,
                                            display_labels=["clean", "buggy"], cmap="Blues", ax=ax,
                                            colorbar=False)
    ax.set_title("Test 2017 confusion matrix (champion decision rule)")
    plt.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    f = fair[fair["eligible"]].sort_values("recall")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    if fair_before is not None:
        b = fair_before.set_index("project").loc[f["project"], "recall"]
        ax.barh([y + 0.2 for y in range(len(f))], b.values, height=0.4, color="#C0392B", label="Single threshold (gate failed)")
        ax.barh([y - 0.2 for y in range(len(f))], f["recall"], height=0.4, color="#2E8B57", label="Per-project thresholds (gate passed)")
        ax.set_yticks(range(len(f)), f["project"])
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    else:
        ax.barh(f["project"], f["recall"], color="#2E8B57")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall on buggy commits (test 2017)")
    ax.set_title("Fairness test: recall per project")
    plt.tight_layout()
    fig.savefig(FIGURES / "recall_per_project.png", dpi=200)
    plt.close(fig)


def promote(bundle: dict, test_metrics: dict, reason: str, evaluated_on: str = "test_2017", train_years=None):
    dst = MODELS / "champion"
    dst.mkdir(exist_ok=True)
    joblib.dump(bundle, dst / "model.joblib")   # the bundle as approved, incl. its decision rule
    meta = {"name": bundle["name"], "run_id": bundle["run_id"], "threshold": bundle["threshold"],
            "per_project_thresholds": bool(bundle.get("use_project_thresholds")),
            "test_metrics": test_metrics, "evaluated_on": evaluated_on,
            "train_years": list(train_years or load_params()["data"]["train_years"]),
            "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reason": reason}
    P = load_params()
    try:
        client = MlflowClient()
        mv = mlflow.register_model(f"runs:/{bundle['run_id']}/model", P["mlflow"]["registered_model"])
        client.set_registered_model_alias(P["mlflow"]["registered_model"], "champion", mv.version)
        client.set_model_version_tag(P["mlflow"]["registered_model"], mv.version, "gate", "passed")
        meta["registry_version"] = int(mv.version)
    except Exception as e:  # registry is optional; the file-based champion still works
        meta["registry_version"] = f"not registered ({e.__class__.__name__})"
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    log = REPORTS / "registry_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["promoted_at", "model", "run_id", "registry_version", "evaluated_on", "pr_auc", "recall", "reason"])
        w.writerow([meta["promoted_at"], bundle["name"], bundle["run_id"], meta["registry_version"],
                    evaluated_on, test_metrics["pr_auc"], test_metrics["recall"], reason])
    return meta


def main(strict: bool = False):
    P = load_params()
    G = P["gate"]
    mlflow.set_tracking_uri(mlflow_uri())
    test = pd.read_csv(PROCESSED / "test.csv")
    cand = joblib.load(MODELS / "candidate" / "model.joblib")
    cand["use_project_thresholds"] = False
    cand_m, proba, pred = score(cand, test)

    champ_path = MODELS / "champion" / "model.joblib"
    champ_m = score(joblib.load(champ_path), test)[0] if champ_path.exists() else None
    fair = per_project(test, pred, G["fairness_min_rows"])
    checks = run_gate(cand_m, champ_m, fair, G)
    passed = all(c["passed"] for c in checks)
    attempts = [{"strategy": "single global threshold", "passed": passed, "checks": checks,
                 "test_metrics": cand_m}]
    fair_before = None

    # Automatic refinement: if only the fairness test failed, switch on the
    # per-project thresholds tuned on validation data and run the gate again.
    fairness_failed = any(not c["passed"] and c["check"].startswith("Fairness") for c in checks)
    if not passed and fairness_failed and cand.get("project_thresholds"):
        print("Fairness test failed -> refining: per-project thresholds tuned on validation data")
        fair_before = fair
        cand["use_project_thresholds"] = True
        cand_m, proba, pred = score(cand, test)
        fair = per_project(test, pred, G["fairness_min_rows"])
        checks = run_gate(cand_m, champ_m, fair, G)
        passed = all(c["passed"] for c in checks)
        attempts.append({"strategy": "per-project thresholds", "passed": passed, "checks": checks,
                         "test_metrics": cand_m})

    relog = False
    try:
        mlflow.MlflowClient().get_run(cand["run_id"])
        run_ctx = mlflow.start_run(run_id=cand["run_id"])
    except Exception:
        relog = True   # tracking store was reset but DVC restored the model from cache
        mlflow.set_experiment(P["mlflow"]["experiment"])
        run_ctx = mlflow.start_run(run_name=f"evaluate_{cand['name']}", tags={"source_run_id": cand["run_id"]})
    with run_ctx as active:
        cand["run_id"] = active.info.run_id
        if relog:
            mlflow.sklearn.log_model(cand["pipeline"], name="model", serialization_format="cloudpickle",
                                     input_example=test.head(3)[[c for c in test.columns if c not in (TARGET, "commit_id", "year")]])
        mlflow.log_metrics({f"test_{k}": v for k, v in cand_m.items()})
        mlflow.set_tag("gate", "passed" if passed else "failed")
        mlflow.set_tag("decision_rule", attempts[-1]["strategy"])
        if cand.get("use_project_thresholds"):
            mlflow.log_dict(cand["project_thresholds"], "project_thresholds.json")
    plots(test, pred, fair, fair_before)

    result = {"candidate": cand["name"], "test_metrics": cand_m, "champion_test_metrics": champ_m,
              "attempts": attempts, "checks": checks, "passed": passed,
              "per_project": fair.to_dict(orient="records")}
    if passed:
        result["promoted"] = promote(cand, cand_m, f"passed quality gate ({attempts[-1]['strategy']})")
    (REPORTS / "gate.json").write_text(json.dumps(result, indent=2, default=str))
    (REPORTS / "metrics.json").write_text(json.dumps(cand_m, indent=2))

    for a in attempts:
        print(f"\nGate attempt - {a['strategy']}:")
        print("  test 2017: " + "  ".join(f"{k}={v}" for k, v in a["test_metrics"].items()))
        for c in a["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']:<48} value={c['value']}  limit={c['limit']}")
    hard_fail = any(not c["passed"] and not c["check"].startswith("No regression") for c in checks)
    if passed:
        print("GATE PASSED - candidate promoted to champion")
    elif hard_fail:
        print("GATE FAILED - candidate rejected, champion unchanged")
    else:
        print("NOT PROMOTED - candidate is not better than the current champion, champion unchanged")
    # A candidate that merely fails to beat the champion is not an error (the
    # champion keeps serving). Failing an absolute or fairness check is: in CI
    # (--strict) that stops the workflow before a Docker image is built.
    if strict and hard_fail:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="exit 1 if the gate fails (used in CI)")
    main(ap.parse_args().strict)
