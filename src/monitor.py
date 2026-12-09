"""Stage 4 - monitor: data drift, prediction drift, performance and label maturity.

Each later year (2018, 2019) arrives as a "production" batch. For every batch
the champion is scored and compared with its training data:
  * Data drift        - Population Stability Index (PSI) per feature
  * Prediction drift  - PSI of the model's risk scores
  * Performance       - PR-AUC on the batch once labels exist
  * Label maturity    - batch bug rate / training bug rate. Bugs are found
                        months after a commit (label latency), so a very low
                        rate means the labels are not ready to learn from.
The output decides whether retraining is needed and whether it is safe.
Optionally (--api-log) it also checks live requests logged by the API.
"""
import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import metrics
from src.config import FIGURES, MODELS, PROCESSED, REPORTS, ROOT, TARGET, load_params
from src.predict import predict

DRIFT_FEATURES = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp", "fix"]


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference data.
    < 0.10 stable, 0.10-0.20 moderate shift, > 0.20 significant shift."""
    ref = pd.Series(reference).dropna().astype(float)
    cur = pd.Series(current).dropna().astype(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                     # binary / near-constant feature
        edges = np.unique(np.concatenate([[-np.inf], np.unique(ref), [np.inf]]))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / max(len(ref), 1)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def check_batch(name: str, batch: pd.DataFrame, reference: pd.DataFrame, champ: dict,
                ref_scores, baseline_pr_auc: float, M: dict) -> dict:
    proba, _, _ = predict(champ, batch)
    feature_psi = {f: round(psi(reference[f], batch[f]), 4) for f in DRIFT_FEATURES}
    drifted = [f for f, v in feature_psi.items() if v > M["psi_alert"]]
    out = {"batch": name, "rows": int(len(batch)),
           "feature_psi": feature_psi, "drifted_features": drifted,
           "prediction_psi": round(psi(ref_scores, proba), 4),
           "mean_risk_score": round(float(np.mean(proba)), 4)}
    if TARGET in batch and batch[TARGET].notna().all():
        perf = metrics.compute(batch[TARGET], proba, champ["threshold"], churn=batch["la"] + batch["ld"])
        out["pr_auc"] = perf["pr_auc"]
        out["roc_auc"] = perf["roc_auc"]
        out["bug_rate"] = round(float(batch[TARGET].mean()), 4)
        out["label_maturity"] = round(out["bug_rate"] / float(reference[TARGET].mean()), 3)
        out["pr_auc_drop"] = round(baseline_pr_auc - perf["pr_auc"], 4)
    data_drift = len(drifted) >= M["min_drifted_features"] or out["prediction_psi"] > M["psi_alert"]
    perf_drop = out.get("pr_auc_drop", 0) > M["max_pr_auc_drop"]
    mature = out.get("label_maturity", 1.0) >= M["min_label_maturity"]
    out["retrain_recommended"] = bool(data_drift or perf_drop)
    out["labels_mature"] = bool(mature)
    out["retrain_allowed"] = bool(out["retrain_recommended"] and mature)
    reasons = []
    if data_drift:
        reasons.append(f"data drift ({len(drifted)} features PSI>{M['psi_alert']}, prediction PSI {out['prediction_psi']})")
    if perf_drop:
        reasons.append(f"PR-AUC dropped {out['pr_auc_drop']:.3f}")
    if out["retrain_recommended"] and not mature:
        reasons.append(f"BLOCKED: labels immature (bug rate only {out['label_maturity']:.0%} of training)")
    out["decision"] = ("RETRAIN" if out["retrain_allowed"] else "HOLD") + (": " + "; ".join(reasons) if reasons else ": stable")
    return out


def api_log_batch() -> pd.DataFrame | None:
    log = ROOT / "logs" / "predictions.jsonl"
    if not log.exists():
        return None
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return pd.DataFrame([r["input"] for r in rows]) if rows else None


def main(include_api_log: bool = False):
    P = load_params()
    M = P["monitor"]
    champ = joblib.load(MODELS / "champion" / "model.joblib")
    meta = json.loads((MODELS / "champion" / "meta.json").read_text())
    baseline = meta["test_metrics"]["pr_auc"]
    # Reference = the data the CURRENT champion was trained on (changes after a retrain)
    lo, hi = meta.get("train_years", P["data"]["train_years"])
    everything = pd.concat([pd.read_csv(f) for f in PROCESSED.glob("*.csv")], ignore_index=True)
    reference = everything[(everything["year"] >= lo) & (everything["year"] <= hi)]
    print(f"Champion {meta['name']} (trained on {lo}-{hi}); baseline PR-AUC {baseline}")
    ref_scores = predict(champ, reference.sample(min(20000, len(reference)), random_state=0))[0]

    results = []
    for y in P["data"]["monitor_batches"]:
        if y <= hi:            # already part of the champion's training data
            continue
        batch = pd.read_csv(PROCESSED / f"batch_{y}.csv")
        results.append(check_batch(f"batch_{y}", batch, reference, champ, ref_scores, baseline, M))
    if include_api_log and (live := api_log_batch()) is not None and len(live) >= 30:
        results.append(check_batch("api_live", live, reference, champ, ref_scores, baseline, M))

    hist_file = REPORTS / "monitoring_history.json"
    history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    history.append({"champion": meta["name"], "version": meta.get("registry_version"),
                    "reference_years": [lo, hi], "batches": results})
    hist_file.write_text(json.dumps(history, indent=2))
    (REPORTS / "monitoring.json").write_text(json.dumps({"champion": meta["name"], "reference_years": [lo, hi],
                                                         "baseline_pr_auc": baseline, "batches": results}, indent=2))
    for r in results:
        perf = f"PR-AUC {r['pr_auc']:.3f} (drop {r['pr_auc_drop']:+.3f}), bug rate {r['bug_rate']:.1%}, " \
               f"label maturity {r['label_maturity']:.2f}" if "pr_auc" in r else "no labels"
        print(f"{r['batch']}: {perf}; drifted features {r['drifted_features']}; prediction PSI {r['prediction_psi']}")
        print(f"   -> {r['decision']}")
    plot(results, reference, meta)


def plot(results, reference, meta):
    psi_df = pd.DataFrame({r["batch"]: r["feature_psi"] for r in results})
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(psi_df.values, cmap="RdYlGn_r", vmin=0, vmax=0.4, aspect="auto")
    ax.set_xticks(range(psi_df.shape[1]), psi_df.columns)
    ax.set_yticks(range(psi_df.shape[0]), psi_df.index)
    for i in range(psi_df.shape[0]):
        for j in range(psi_df.shape[1]):
            ax.text(j, i, f"{psi_df.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="PSI (>0.20 = significant drift)")
    ax.set_title(f"Feature drift vs champion's training data {meta['train_years'][0]}-{meta['train_years'][1]}"
                 if "train_years" in meta else "Feature drift vs training data (PSI)", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES / "drift_psi.png", dpi=200)
    fig.savefig(FIGURES / f"drift_psi_v{meta.get('registry_version', 'x')}.png", dpi=200)
    plt.close(fig)

    labelled = [r for r in results if "pr_auc" in r]
    if labelled:
        first = meta.get("evaluated_on", "test_2017")
        first_df = pd.read_csv(PROCESSED / ("test.csv" if first == "test_2017" else f"{first}.csv"))
        names = [first] + [r["batch"] for r in labelled if r["batch"] != first]
        pr = [meta["test_metrics"]["pr_auc"]] + [r["pr_auc"] for r in labelled if r["batch"] != first]
        bug = [float(first_df[TARGET].mean())] + [r["bug_rate"] for r in labelled if r["batch"] != first]
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.plot(names, pr, marker="o", color="#16324F", label="Champion PR-AUC")
        ax.plot(names, bug, marker="s", color="#C0392B", label="Observed bug rate")
        ax.axhline(float(reference[TARGET].mean()), ls="--", color="#C0392B", lw=1, alpha=0.6,
                   label="Training bug rate")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Performance and label maturity over time")
        for x, v in zip(names, pr, strict=True):
            ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        plt.tight_layout()
        fig.savefig(FIGURES / "performance_over_time.png", dpi=200)
        fig.savefig(FIGURES / f"performance_over_time_v{meta.get('registry_version', 'x')}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-log", action="store_true", help="also check requests logged by the API")
    main(ap.parse_args().api_log)
