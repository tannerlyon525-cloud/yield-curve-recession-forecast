"""Integrity checks on the saved pipeline outputs and the cached data snapshot."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C, metrics as X

R = C.RESULTS_DIR
pytestmark = pytest.mark.skipif(not (R / "oos_predictions.csv").exists(), reason="run run_pipeline.py first")


def test_raw_snapshot_matches_manifest_hashes():
    man = json.loads((C.RAW_DIR / "manifest.json").read_text())
    for sid, meta in man["series"].items():
        assert hashlib.sha256((C.RAW_DIR / f"{sid}.csv").read_bytes()).hexdigest() == meta["sha256"], sid


def test_predictions_are_probabilities_and_start_at_eval_start():
    p = pd.read_csv(R / "oos_predictions.csv", parse_dates=["origin_month"])
    assert p["prob"].between(0, 1).all()
    assert p["origin_month"].min() >= pd.Timestamp(C.EVAL_START)


def test_training_set_only_grows_over_time():
    p = pd.read_csv(R / "oos_predictions.csv", parse_dates=["origin_month"]).sort_values("origin_month")
    for _, g in p.groupby("model"):
        assert (g["n_train"].diff().dropna() >= 0).all()


def test_no_label_before_it_could_be_known():
    """Labels only exist for origins whose 12-month window is complete."""
    panel = pd.read_csv(R / "panel.csv", parse_dates=["origin_month"]).set_index("origin_month")
    assert panel["y12_any"].iloc[-C.HORIZON:].isna().all()
    assert panel["y12_any"].iloc[:-C.HORIZON].dropna().isin([0, 1]).all()


def test_saved_scores_reproduce_from_saved_predictions():
    p = pd.read_csv(R / "oos_predictions.csv", parse_dates=["origin_month"]).dropna(subset=["y"])
    n = p["model"].nunique()
    keep = p.groupby("origin_month")["model"].nunique()
    p = p[p["origin_month"].isin(keep[keep == n].index)]
    s = pd.read_csv(R / "scores_by_window.csv")
    s = s[s["window"].str.startswith("1990-2025")].set_index("model")
    for m, g in p.groupby("model"):
        assert np.isclose(X.brier(g["y"], g["prob"]), s.loc[m, "brier"], atol=1e-9)


def test_current_forecast_is_for_the_last_complete_month():
    summ = json.loads((R / "summary.json").read_text())
    cur = pd.read_csv(R / "current_probabilities.csv")
    assert set(cur["origin_month"]) == {summ["data"]["last_complete_month"]}
    assert cur["prob"].between(0, 1).all()
