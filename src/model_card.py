"""Stage 6 - governance: generate the model card from the pipeline's own outputs.

The card is rebuilt on every run, so documentation can never drift away from
the model that is actually deployed. It records intended use, data lineage,
metrics, fairness results, known limitations and the promotion history.
"""
import json
from datetime import datetime, timezone

import pandas as pd

from src.config import MODELS, REPORTS


def load(name):
    f = REPORTS / name
    return json.loads(f.read_text()) if f.exists() else None


def main():
    meta = json.loads((MODELS / "champion" / "meta.json").read_text())
    gate, splits, val = load("gate.json"), load("splits.json"), load("data_validation.json")
    mon, iters, retr = load("monitoring.json"), load("train_iterations.json"), load("retraining.json")
    log = pd.read_csv(REPORTS / "registry_log.csv") if (REPORTS / "registry_log.csv").exists() else None
    m = meta["test_metrics"]

    lines = [
        "# Model card: risky-commit-classifier",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `src/model_card.py`._",
        "",
        "## Intended use",
        "Scores each commit/pull request for the risk of introducing a bug, so CI/CD can route risky "
        "changes to extra review or testing before merge. It supports reviewers; it must not block "
        "merges on its own or be used to rate individual developers.",
        "",
        "## Current champion",
        f"- Model: `{meta['name']}` (MLflow run `{meta['run_id']}`, registry version {meta['registry_version']})",
        f"- Decision rule: global threshold {meta['threshold']:.2f}"
        + (" with per-project thresholds" if meta.get("per_project_thresholds") else ""),
        f"- Promoted: {meta['promoted_at']} - {meta['reason']}",
        f"- Evaluated on `{meta.get('evaluated_on', 'test_2017')}`: PR-AUC {m['pr_auc']}, ROC-AUC {m['roc_auc']}, "
        f"recall {m['recall']}, precision {m['precision']}, F1 {m['f1']}",
        "",
        "## Data and lineage",
        "- Source: ApacheJIT (Keshavarz & Nagappan, MSR 2022), CC BY 4.0, versioned with DVC.",
        f"- Validation: {val['rows_in']:,} rows in, {val['year_mismatch_fixed']:,} year fixes, "
        f"{val['excluded_rows']:,} apache/hadoop rows excluded (unreliable labels), {val['rows_out']:,} rows out."
        if val else "",
        "- Time-based splits:" if splits else "",
    ]
    if splits:
        for k, v in splits.items():
            lines.append(f"  - {k}: {v['rows']:,} rows, years {v['years'][0]}-{v['years'][1]}, bug rate {v['bug_rate']:.1%}")
    if iters:
        lines += ["", "## Training iterations (validation 2016)", "| Iteration | PR-AUC | ROC-AUC | F1 | Recall |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [f"| {r['name']} | {r['pr_auc']} | {r['roc_auc']} | {r['f1']} | {r['recall']} |" for r in iters["iterations"]]
        lines.append(f"Selected automatically by `{iters['selection_metric']}`: **{iters['selected']}**.")
    if gate:
        lines += ["", "## Quality gate (test 2017)"]
        for a in gate.get("attempts", []):
            lines.append(f"- {a['strategy']}: {'PASSED' if a['passed'] else 'FAILED'} - "
                         + "; ".join(f"{c['check']} {'ok' if c['passed'] else 'FAIL'}" for c in a["checks"]))
        lines += ["", "### Fairness across projects", "| Project | Rows | Bug rate | Recall | False alarm rate |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [f"| {r['project']} | {r['rows']} | {r['bug_rate']} | {r['recall']} | {r['false_alarm_rate']} |"
                  for r in gate["per_project"]]
    if mon:
        lines += ["", "## Monitoring"]
        lines += [f"- {b['batch']}: {b['decision']}" for b in mon["batches"]]
    if retr:
        lines += ["", "## Retraining"]
        lines += [f"- {r['batch']}: {r['action']}" + (f" (PR-AUC {r['champion']['pr_auc']} -> {r['challenger']['pr_auc']})"
                                                       if "challenger" in r else f" - {r['reason']}") for r in retr]
    if log is not None:
        lines += ["", "## Promotion audit log", log.to_markdown(index=False) if hasattr(log, "to_markdown") else log.to_string()]
    lines += ["", "## Known limitations",
              "- Labels come from the SZZ algorithm, which is noisy and biased towards large commits.",
              "- Label latency: recent commits look clean until bugs are found, so recent batches understate risk.",
              "- Only Java Apache projects; projects unseen in training get no project-specific adjustment.",
              "- Per-project thresholds raise recall for low-bug-rate projects at the cost of more false alarms.",
              "", "_Gate thresholds and monitoring limits: see `params.yaml` (gate, monitor)._"]
    (REPORTS / "model_card.md").write_text("\n".join(x for x in lines if x is not None))
    print("Wrote reports/model_card.md")


if __name__ == "__main__":
    main()
