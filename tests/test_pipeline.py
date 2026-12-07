"""Validation checks for the pipeline. Run after `python run_all.py`:   python -m pytest -q tests
They check for leakage between splits, clean feature tables, the scoring helpers, and that the
saved results still show the headline numbers reported in the final report."""
import json
import os
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from eval_tools import pick_threshold, score_binary, process_level_columns  # noqa: E402

PROCESSED = os.path.join("data", "processed")
need_data = pytest.mark.skipif(not os.path.exists(os.path.join(PROCESSED, "features.pkl")),
                               reason="run `python run_all.py` first")


@pytest.fixture(scope="module")
def data():
    X = pd.read_pickle(os.path.join(PROCESSED, "features.pkl"))
    info = pd.read_pickle(os.path.join(PROCESSED, "labels.pkl"))
    splits = pd.read_csv(os.path.join(PROCESSED, "splits.csv"), index_col=0).loc[X.index]
    return X, info, splits


def load(name):
    return json.load(open(os.path.join("results", name)))


# ---------- data and leakage ----------
@need_data
def test_feature_table_is_clean(data):
    X, info, _ = data
    assert X.shape[1] == 46
    assert np.isfinite(X.values).all()
    assert not {"Category", "Class"} & set(X.columns), "label columns must not be features"
    assert len(X) == len(info)


@need_data
def test_no_duplicate_rows_left(data):
    X, _, _ = data
    assert not X.duplicated().any()


@need_data
def test_split_b_has_no_shared_malware_samples(data):
    _, info, splits = data
    mal = info.is_malware == 1
    parts = {p: set(info.loc[mal & (splits.split_b == p), "sample_id"]) for p in ("train", "val", "test")}
    assert not parts["train"] & parts["val"]
    assert not parts["train"] & parts["test"]
    assert not parts["val"] & parts["test"]


@need_data
def test_locked_test_families_never_in_training(data):
    _, info, splits = data
    test_fams = set(info.loc[(splits.split_b == "test") & (info.is_malware == 1), "family"])
    assert test_fams == {"Ransomware-Conti", "Spyware-TIBS", "Trojan-Reconyc"}
    train_fams = set(info.loc[splits.split_b.isin(["train", "val"]), "family"])
    assert not test_fams & train_fams


@need_data
def test_every_row_in_exactly_one_part(data):
    _, _, splits = data
    for col in ("split_a", "split_b"):
        assert splits[col].isin(["train", "val", "test"]).all()


# ---------- scoring helpers ----------
def test_score_binary_counts():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.9, 0.8, 0.2])
    s = score_binary(y, p, 0.5)
    assert (s["tn"], s["fp"], s["fn"], s["tp"]) == (1, 1, 1, 1)
    assert s["false_alarm_rate"] == 0.5 and s["recall"] == 0.5


def test_pick_threshold_respects_false_alarm_budget():
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(1000), np.ones(1000)]
    p = np.r_[rng.uniform(0, 0.6, 1000), rng.uniform(0.4, 1, 1000)]
    t = pick_threshold(y, p, max_far=0.01)
    assert (p[y == 0] >= t).mean() <= 0.01


def test_process_columns_exclude_machine_wide():
    cols = ["svcscan.nservices", "modules.nmodules", "callbacks.ncallbacks", "malfind.ninjections", "pslist.nproc"]
    assert process_level_columns(cols) == ["malfind.ninjections", "pslist.nproc"]


# ---------- headline results (regression checks) ----------
@pytest.mark.skipif(not os.path.exists("results/generalization.json"), reason="run the pipeline first")
def test_headline_results_still_hold():
    g = load("generalization.json")["T1_locked_test_all_columns"]["XGBoost"]["at_0.5"]
    assert g["recall"] >= 0.99 and g["false_alarm_rate"] <= 0.01
    lofo = load("model_comparison.json")["lofo"]["XGBoost"]["at_0.5"]
    assert lofo["recall"] >= 0.99
    ext = load("external_test.json")["results"]["all_columns"]["XGBoost"]
    assert ext["flagged"] == 9
