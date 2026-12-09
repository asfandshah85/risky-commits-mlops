"""Print a Markdown summary of the latest pipeline run (used as the GitHub Actions job summary)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"


def load(name):
    f = R / name
    return json.loads(f.read_text()) if f.exists() else None


it, gate, mon, retr = load("train_iterations.json"), load("gate.json"), load("monitoring.json"), load("retraining.json")
print("## Risky-commit model: pipeline summary\n")
if it:
    print("### Training iterations (validation 2016)\n\n| Iteration | PR-AUC | ROC-AUC | F1 | Recall |\n|---|---|---|---|---|")
    for r in it["iterations"]:
        mark = " **(selected)**" if r["name"] == it["selected"] else ""
        print(f"| {r['name']}{mark} | {r['pr_auc']} | {r['roc_auc']} | {r['f1']} | {r['recall']} |")
if gate:
    print(f"\n### Quality gate (test 2017): {'PASSED' if gate['passed'] else 'FAILED'}\n")
    for a in gate.get("attempts", []):
        print(f"**{a['strategy']}** - {'passed' if a['passed'] else 'failed'}\n")
        print("| Check | Value | Limit | Result |\n|---|---|---|---|")
        for c in a["checks"]:
            print(f"| {c['check']} | {c['value']:.3f} | {c['limit']} | {'pass' if c['passed'] else 'FAIL'} |")
        print()
if mon:
    print("### Monitoring\n")
    for b in mon["batches"]:
        print(f"- `{b['batch']}`: {b['decision']}")
if retr:
    print("\n### Retraining\n")
    for r in retr:
        extra = f" (PR-AUC {r['champion']['pr_auc']} -> {r['challenger']['pr_auc']})" if "challenger" in r else ""
        print(f"- `{r['batch']}`: {r['action']}{extra}")
