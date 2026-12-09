"""Data validation: the checks that stop bad data entering the pipeline.

These are the CW1 cleaning rules turned into automated checks. They run as a
pipeline stage and in CI, so a broken upstream extraction (API timeout,
duplicate webhook, parsing bug) fails the build instead of silently
training a worse model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "commit_id": "object", "project": "object", "buggy": "bool", "fix": "bool",
    "year": "int", "author_date": "int",
    "la": "num", "ld": "num", "nf": "num", "nd": "num", "ns": "num", "ent": "num",
    "ndev": "num", "age": "num", "nuc": "num", "aexp": "num", "arexp": "num", "asexp": "num",
}
NON_NEGATIVE = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]


class DataValidationError(ValueError):
    pass


def validate_raw(df: pd.DataFrame, max_missing_frac: float = 0.05) -> dict:
    """Return a report of checks; raise DataValidationError if any hard check fails."""
    errors, report = [], {}

    missing_cols = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"Missing columns: {missing_cols}")

    report["rows"] = int(len(df))
    report["duplicate_commit_ids"] = int(df["commit_id"].duplicated().sum())
    if report["duplicate_commit_ids"]:
        errors.append(f"{report['duplicate_commit_ids']} duplicate commit_id values")

    num = df[NON_NEGATIVE].apply(pd.to_numeric, errors="coerce")
    report["non_numeric_cells"] = int(num.isna().sum().sum() - df[NON_NEGATIVE].isna().sum().sum())
    if report["non_numeric_cells"]:
        errors.append(f"{report['non_numeric_cells']} non-numeric values in numeric columns")

    report["negative_values"] = int((num < 0).sum().sum())
    if report["negative_values"]:
        errors.append(f"{report['negative_values']} negative values in count/metric columns")

    # Entropy of a change can never exceed log2(number of files touched)
    max_ent = np.log2(num["nf"].clip(lower=1)) + 1e-6
    report["impossible_entropy"] = int((num["ent"] > max_ent).sum())
    if report["impossible_entropy"]:
        errors.append(f"{report['impossible_entropy']} rows with ent > log2(nf)")

    missing_frac = df[NON_NEGATIVE].isna().mean()
    report["max_missing_fraction"] = float(missing_frac.max())
    if report["max_missing_fraction"] > max_missing_frac:
        errors.append(f"missing values above {max_missing_frac:.0%} in {missing_frac.idxmax()}")

    labels = set(df["buggy"].astype(str).str.lower().unique())
    if not labels <= {"true", "false", "1", "0"}:
        errors.append(f"unexpected target values {sorted(labels)}")

    report["passed"] = not errors
    report["errors"] = errors
    if errors:
        raise DataValidationError("; ".join(errors))
    return report


def validate_request(record: dict) -> list[str]:
    """Light checks for a single prediction request (used by the API)."""
    problems = []
    for col in NON_NEGATIVE:
        v = record.get(col)
        if v is not None and v < 0:
            problems.append(f"{col} must be >= 0")
    nf, ent = record.get("nf"), record.get("ent")
    if nf and ent is not None and ent > np.log2(max(nf, 1)) + 1e-6:
        problems.append("ent cannot exceed log2(nf)")
    return problems
