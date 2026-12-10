"""Stage 2 - train: one MLflow run per pipeline iteration, best one becomes the candidate.

Each iteration in params.yaml is trained on the training years, its decision
threshold is tuned on the validation year, and everything (parameters,
metrics, model, plots, data version, git commit) is logged to MLflow. The
iteration with the best validation PR-AUC is selected automatically.
"""
import json
import subprocess
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.pipeline import Pipeline

from src import metrics
from src.config import FIGURES, MODELS, PROCESSED, RAW_FEATURES, REPORTS, ROOT, TARGET, load_params, mlflow_uri
from src.features import CommitPreprocessor
from src.predict import tune_project_thresholds

MODEL_TYPES = {"logistic_regression": LogisticRegression,
               "hist_gradient_boosting": HistGradientBoostingClassifier}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "not-a-git-repo"


def data_version() -> str:
    """DVC content hash of the raw data, so every run records the exact data it used."""
    dvc_file = ROOT / "data" / "raw" / "apachejit_total.csv.dvc"
    if dvc_file.exists():
        for line in dvc_file.read_text().splitlines():
            if "md5:" in line:
                return line.split("md5:")[1].strip()
    return "untracked"


def build_pipeline(model: str, params: dict, feat: dict, seed: int) -> Pipeline:
    clf_params = dict(params)
    clf_params["random_state"] = seed
    return Pipeline([
        ("prep", CommitPreprocessor(feat["cap_quantile"], feat["skew_threshold"])),
        ("clf", MODEL_TYPES[model](**clf_params)),
    ])


def fit_and_score(it: dict, train: pd.DataFrame, valid: pd.DataFrame, P: dict):
    pipe = build_pipeline(it["model"], it["params"], P["features"], P["train"]["random_state"])
    t0 = time.time()
    pipe.fit(train[RAW_FEATURES], train[TARGET])
    fit_seconds = time.time() - t0
    proba = pipe.predict_proba(valid[RAW_FEATURES])[:, 1]
    threshold = metrics.tune_threshold(valid[TARGET], proba)
    m = metrics.compute(valid[TARGET], proba, threshold, churn=valid["la"] + valid["ld"])
    return pipe, threshold, m, proba, fit_seconds


def main():
    P = load_params()
    train = pd.read_csv(PROCESSED / "train.csv")
    valid = pd.read_csv(PROCESSED / "valid.csv")

    mlflow.set_tracking_uri(mlflow_uri())
    mlflow.set_experiment(P["mlflow"]["experiment"])
    results = []

    for it in P["train"]["iterations"]:
        with mlflow.start_run(run_name=it["name"]) as run:
            pipe, threshold, m, proba, secs = fit_and_score(it, train, valid, P)
            mlflow.set_tags({"iteration": it["name"], "git_commit": git_commit(),
                             "data_version": data_version(), "stage": "train"})
            mlflow.log_params({"model": it["model"], **it["params"], "threshold": threshold,
                               "train_rows": len(train), "valid_rows": len(valid)})
            mlflow.log_metrics({f"valid_{k}": v for k, v in m.items()} | {"fit_seconds": secs})
            mlflow.log_input(mlflow.data.from_pandas(train, name="train_2003_2015", targets=TARGET),
                             context="training")

            fig, ax = plt.subplots(figsize=(5, 4))
            PrecisionRecallDisplay.from_predictions(valid[TARGET], proba, ax=ax, name=it["name"])
            ax.set_title(f"Validation PR curve ({it['name']})")
            mlflow.log_figure(fig, "pr_curve_valid.png")
            plt.close(fig)

            example = train[RAW_FEATURES].head(3)
            # cloudpickle: the custom CommitPreprocessor is not supported by skops.
            # Only models produced by this pipeline are ever loaded, so this is safe here.
            # No code_paths: copying src/ into the artefact fails on Windows temp folders,
            # and the model is loaded from inside this project, where src/ is importable.
            mlflow.sklearn.log_model(pipe, name="model",
                                     serialization_format="cloudpickle",
                                     signature=infer_signature(example, pipe.predict_proba(example)[:, 1]),
                                     input_example=example)
            results.append({"name": it["name"], "run_id": run.info.run_id, "threshold": threshold,
                            "fit_seconds": round(secs, 2), **m, "_pipe": pipe})
            print(f"{it['name']:<32} valid PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  "
                  f"F1 {m['f1']:.3f}  recall {m['recall']:.3f}  threshold {threshold:.2f}  ({secs:.1f}s)")

    key = P["train"]["selection_metric"]
    best = max(results, key=lambda r: r[key])
    # Per-project thresholds, tuned on validation. Kept switched off; the evaluate
    # stage turns them on automatically only if the fairness test fails.
    proba_valid = best["_pipe"].predict_proba(valid[RAW_FEATURES])[:, 1]
    project_thr = tune_project_thresholds(valid["project"], valid[TARGET], proba_valid,
                                          target_recall=best["recall"])
    bundle = {"pipeline": best["_pipe"], "threshold": best["threshold"], "name": best["name"],
              "project_thresholds": project_thr, "use_project_thresholds": False,
              "run_id": best["run_id"], "valid_metrics": {k: best[k] for k in best if not k.startswith("_")
                                                          and k not in ("name", "run_id")}}
    (MODELS / "candidate").mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS / "candidate" / "model.joblib")

    table = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (REPORTS / "train_iterations.json").write_text(json.dumps({"selected": best["name"],
                                                               "selection_metric": key,
                                                               "iterations": table}, indent=2))
    plot_iterations(table)
    print(f"\nSelected candidate: {best['name']} (best validation {key} = {best[key]:.3f})")


def plot_iterations(rows):
    df = pd.DataFrame(rows).set_index("name")[["pr_auc", "roc_auc", "f1", "recall", "effort_recall_20"]]
    df.columns = ["PR-AUC", "ROC-AUC", "F1", "Recall", "Recall@20% effort"]
    ax = df.T.plot.bar(figsize=(9, 4.2), rot=0, color=["#8FA3B5", "#2E8B57", "#16324F"])
    ax.set_ylim(0, 1)
    ax.set_title("Validation metrics per pipeline iteration (2016)")
    ax.legend(title="", fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURES / "iterations.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
