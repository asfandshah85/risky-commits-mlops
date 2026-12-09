"""Stage 5 - retrain: champion / challenger, triggered by the monitor.

For each production batch the monitor marked RETRAIN (drift or performance
drop, with mature labels), a challenger is trained on a longer window that
includes the newer data, using the same configuration as the champion:
  * fit on all years before the previous one, tune thresholds on the previous year
  * compare challenger and champion on the batch itself (data neither model saw)
  * promote only if the challenger is better on PR-AUC AND passes the same
    quality gate (absolute minimums + fairness) as the original model.
Batches marked HOLD are skipped and the reason is recorded.
"""
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from src.config import MODELS, PROCESSED, RAW_FEATURES, REPORTS, TARGET, load_params, mlflow_uri
from src.evaluate import per_project, promote, run_gate, score
from src.metrics import tune_threshold
from src.predict import tune_project_thresholds
from src.train import build_pipeline, data_version, git_commit


def all_rows() -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in sorted(PROCESSED.glob("*.csv"))
             if f.stem in {"train", "valid", "test"} or f.stem.startswith("batch_")]
    return pd.concat(parts, ignore_index=True)


def main():
    P = load_params()
    mlflow.set_tracking_uri(mlflow_uri())
    mlflow.set_experiment(P["mlflow"]["experiment"])
    monitoring = json.loads((REPORTS / "monitoring.json").read_text())
    data = all_rows()
    history = []

    for b in monitoring["batches"]:
        if not b["batch"].startswith("batch_"):
            continue
        year = int(b["batch"].split("_")[1])
        if not b["retrain_allowed"]:
            history.append({"batch": b["batch"], "action": "skipped", "reason": b["decision"]})
            print(f"{b['batch']}: skipped -> {b['decision']}")
            continue

        champ = joblib.load(MODELS / "champion" / "model.joblib")
        it = next(i for i in P["train"]["iterations"] if i["name"] == champ["name"].split("+")[0])
        fit = data[data["year"] <= year - 2]
        tune = data[data["year"] == year - 1]
        batch = data[data["year"] == year]

        with mlflow.start_run(run_name=f"retrain_challenger_{year}") as run:
            pipe = build_pipeline(it["model"], it["params"], P["features"], P["train"]["random_state"])
            pipe.fit(fit[RAW_FEATURES], fit[TARGET])
            proba_tune = pipe.predict_proba(tune[RAW_FEATURES])[:, 1]
            thr = tune_threshold(tune[TARGET], proba_tune)
            challenger = {"pipeline": pipe, "threshold": thr, "name": f"{it['name']}+retrain_{year}",
                          "run_id": run.info.run_id,
                          "project_thresholds": tune_project_thresholds(tune["project"], tune[TARGET], proba_tune,
                                                                        target_recall=0.75),
                          "use_project_thresholds": champ.get("use_project_thresholds", False)}
            ch_m, _, ch_pred = score(challenger, batch)
            cp_m, _, _ = score(champ, batch)
            fair = per_project(batch, ch_pred, P["gate"]["fairness_min_rows"])
            checks = run_gate(ch_m, None, fair, P["gate"])
            better = ch_m["pr_auc"] > cp_m["pr_auc"]
            checks.append({"check": "Challenger PR-AUC > champion PR-AUC on new batch",
                           "value": ch_m["pr_auc"], "limit": cp_m["pr_auc"], "passed": bool(better)})
            passed = all(c["passed"] for c in checks)

            mlflow.set_tags({"stage": "retrain", "trigger": b["decision"], "git_commit": git_commit(),
                             "data_version": data_version(), "gate": "passed" if passed else "failed"})
            mlflow.log_params({"model": it["model"], **it["params"], "threshold": thr,
                               "fit_years": f"{int(fit['year'].min())}-{year - 2}", "tune_year": year - 1,
                               "train_rows": len(fit)})
            mlflow.log_metrics({f"batch_{k}": v for k, v in ch_m.items()}
                               | {f"champion_batch_{k}": v for k, v in cp_m.items()})
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle",
                                     input_example=fit[RAW_FEATURES].head(3))

        entry = {"batch": b["batch"], "trigger": b["decision"], "challenger_train_rows": len(fit),
                 "champion": {k: cp_m[k] for k in ("pr_auc", "roc_auc", "recall", "f1")},
                 "challenger": {k: ch_m[k] for k in ("pr_auc", "roc_auc", "recall", "f1")},
                 "checks": checks, "promoted": passed}
        print(f"{b['batch']}: champion PR-AUC {cp_m['pr_auc']:.3f} vs challenger {ch_m['pr_auc']:.3f} "
              f"(recall {cp_m['recall']:.3f} -> {ch_m['recall']:.3f})")
        for c in checks:
            print(f"   [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}  value={c['value']} limit={c['limit']}")
        if passed:
            (MODELS / "candidate").mkdir(exist_ok=True)
            joblib.dump(challenger, MODELS / "candidate" / "model.joblib")
            promote(challenger, ch_m, f"automatic retrain: {b['decision'].split(':', 1)[1].strip()[:80]}",
                    evaluated_on=b["batch"])
            print("   -> challenger promoted to champion")
        else:
            print("   -> champion kept")
        history.append({**entry, "action": "promoted" if passed else "rejected"})

    (REPORTS / "retraining.json").write_text(json.dumps(history, indent=2, default=str))


if __name__ == "__main__":
    main()
