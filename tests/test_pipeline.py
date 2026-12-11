"""Automatic checks: split integrity, no leakage, and that reported numbers
can be recomputed from the saved predictions. Run: python -m pytest -q"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import CLASSES, metrics

SPLITS = os.path.join(ROOT, "data", "splits.csv")


def test_split_sizes_and_classes():
    df = pd.read_csv(SPLITS)
    assert len(df) == 2125
    assert df.path.is_unique
    assert set(df.label) == set(CLASSES)
    assert df.split.value_counts().to_dict() == {"train": 1487, "val": 328, "test": 310}


def test_no_group_in_two_splits():
    df = pd.read_csv(SPLITS)
    assert (df.groupby("group").split.nunique() == 1).all()


def test_leakage_audit_clean_on_hashes():
    d = json.load(open(os.path.join(ROOT, "results", "leakage_check.json")))
    for s in ("val", "test"):
        assert d[s]["byte_identical_to_train"] == 0
        assert d[s]["phash_distance_le_12"] == 0
    assert d["group_overlap_between_splits"] == 0


def test_metrics_function():
    m = metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert m["accuracy"] == 0.75
    assert np.array(m["confusion_matrix"]).sum() == 4


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "results", "*.json"))))
def test_saved_numbers_match_predictions(path):
    d = json.load(open(path))
    if "test_predictions" not in d:
        pytest.skip("no per-image predictions in this file")
    preds = d["test_predictions"]
    acc = sum(p["true"] == p["pred"] for p in preds) / len(preds)
    assert abs(acc - d["test"]["accuracy"]) < 1e-9
    cm = np.array(d["test"]["confusion_matrix"])
    assert abs(np.trace(cm) / cm.sum() - acc) < 1e-9
    expected_n = 310 if d.get("splits_file", "splits.csv") == "splits.csv" else None
    if expected_n:
        assert len(preds) == expected_n
        test_paths = set(pd.read_csv(SPLITS).query("split == 'test'").path)
        assert {p["path"] for p in preds} == test_paths
