"""Data tests: every anomaly type simulated in CW1 must be caught before training."""
import numpy as np
import pytest

from src.data_validation import DataValidationError, validate_raw, validate_request


def test_clean_sample_passes(raw_sample):
    report = validate_raw(raw_sample)
    assert report["passed"] and report["rows"] == len(raw_sample)


def test_duplicate_commit_ids_rejected(raw_sample):
    bad = raw_sample.copy()
    bad.loc[1, "commit_id"] = bad.loc[0, "commit_id"]
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_raw(bad)


def test_negative_line_counts_rejected(raw_sample):
    bad = raw_sample.copy()
    bad.loc[0, "la"] = -5
    with pytest.raises(DataValidationError, match="negative"):
        validate_raw(bad)


def test_impossible_entropy_rejected(raw_sample):
    bad = raw_sample.copy()
    bad.loc[0, ["nf", "ent"]] = [2, 40.0]
    with pytest.raises(DataValidationError, match="ent > log2"):
        validate_raw(bad)


def test_too_many_missing_values_rejected(raw_sample):
    bad = raw_sample.copy()
    bad.loc[bad.sample(frac=0.2, random_state=0).index, "aexp"] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        validate_raw(bad)


def test_text_in_numeric_column_rejected(raw_sample):
    bad = raw_sample.copy().astype({"la": object})
    bad.loc[0, "la"] = "lots"
    with pytest.raises(DataValidationError, match="non-numeric"):
        validate_raw(bad)


def test_missing_column_rejected(raw_sample):
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate_raw(raw_sample.drop(columns=["ent"]))


def test_request_validation():
    assert validate_request({"la": 10, "nf": 2, "ent": 0.9}) == []
    assert validate_request({"la": -1}) == ["la must be >= 0"]
    assert "ent cannot exceed log2(nf)" in validate_request({"nf": 1, "ent": 0.5})
