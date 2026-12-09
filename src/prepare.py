"""Stage 1 - prepare: validate raw data, apply the CW1 cleaning rules, split by time.

Output: data/processed/{train,valid,test,batch_2018,batch_2019}.csv
        reports/data_validation.json, reports/splits.json
"""
import json

import pandas as pd

from src.config import PROCESSED, REPORTS, ROOT, load_params
from src.data_validation import validate_raw


def clean(df: pd.DataFrame, excluded_projects: list[str]) -> tuple[pd.DataFrame, dict]:
    log = {"rows_in": int(len(df))}
    df = df.drop_duplicates(subset="commit_id", keep="first").copy()

    # CW1 finding: 'year' disagreed with the commit timestamp in 1,314 rows
    ts = pd.to_datetime(df["author_date"], unit="s")
    log["year_mismatch_fixed"] = int((ts.dt.year != df["year"]).sum())
    df["year"] = ts.dt.year

    df["project"] = df["project"].astype(str).str.strip().str.lower()
    df["buggy"] = df["buggy"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df["fix"] = df["fix"].astype(str).str.lower().isin(["true", "1"]).astype(int)

    # CW1 finding: apache/hadoop is labelled 0% buggy -> labels unreliable
    log["excluded_rows"] = int(df["project"].isin(excluded_projects).sum())
    df = df[~df["project"].isin(excluded_projects)]
    log["rows_out"] = int(len(df))
    return df, log


def main():
    p = load_params()["data"]
    raw = pd.read_csv(ROOT / p["raw_path"])
    validation = validate_raw(raw)
    df, clean_log = clean(raw, p["excluded_projects"])

    def between(rng):
        return df[(df["year"] >= rng[0]) & (df["year"] <= rng[1])]

    splits = {"train": between(p["train_years"]), "valid": between(p["valid_years"]),
              "test": between(p["test_years"])}
    for y in p["monitor_batches"]:
        splits[f"batch_{y}"] = df[df["year"] == y]

    summary = {}
    for name, part in splits.items():
        part.to_csv(PROCESSED / f"{name}.csv", index=False)
        summary[name] = {"rows": int(len(part)), "bug_rate": round(float(part["buggy"].mean()), 4),
                         "years": [int(part["year"].min()), int(part["year"].max())]}

    (REPORTS / "data_validation.json").write_text(json.dumps({**validation, **clean_log}, indent=2))
    (REPORTS / "splits.json").write_text(json.dumps(summary, indent=2))
    print("Validation passed:", validation["passed"], "| cleaning:", clean_log)
    for k, v in summary.items():
        print(f"  {k:<11} {v['rows']:>6} rows  bug rate {v['bug_rate']:.1%}  years {v['years']}")


if __name__ == "__main__":
    main()
