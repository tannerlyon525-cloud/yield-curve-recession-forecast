"""Strictly out-of-sample expanding-window backtest.

At every forecast origin ``t`` the model is re-estimated using only rows ``s`` whose label was
already observable: ``s + embargo <= t`` (embargo = 12 months = the forecast horizon, because the
label for origin ``s`` looks 12 months forward). The feature row at ``t`` is then scored. Nothing
dated after ``t`` enters training, scaling, or hyper-parameter choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .models import Spec, fit


def training_mask(panel: pd.DataFrame, t: pd.Timestamp, spec: Spec, label: str,
                  embargo: int, expansion_only: bool) -> pd.Series:
    cutoff = t - pd.DateOffset(months=embargo)
    m = (panel.index <= cutoff) & panel[label].notna()
    if spec.features:
        m &= panel[list(spec.features)].notna().all(axis=1).values
    if expansion_only:
        m &= (panel["in_recession"] == 0).values
    if spec.train_start:
        m &= panel.index >= pd.Timestamp(spec.train_start)
    return pd.Series(m, index=panel.index)


def run_backtest(panel: pd.DataFrame, specs: list[Spec], label: str = "y12_any",
                 embargo: int = C.EMBARGO_DEFAULT, expansion_only: bool = True,
                 eval_start: str = C.EVAL_START, min_train: int = C.MIN_TRAIN_MONTHS,
                 verbose: bool = False) -> pd.DataFrame:
    """Return a long DataFrame: origin_month, model, prob, y (NaN if label still censored)."""
    origins = panel.index[panel.index >= pd.Timestamp(eval_start)]
    rows = []
    for t in origins:
        if expansion_only and panel.at[t, "in_recession"] == 1:
            continue                      # the question is "will a recession start?"
        for spec in specs:
            if spec.features and panel.loc[t, list(spec.features)].isna().any():
                continue
            tr = training_mask(panel, t, spec, label, embargo, expansion_only)
            if tr.sum() < min_train:
                continue
            Xtr, ytr = panel.loc[tr, list(spec.features)], panel.loc[tr, label]
            fm = fit(spec, Xtr, ytr)
            xt = panel.loc[[t], list(spec.features)] if spec.features else panel.loc[[t]]
            rows.append((t, spec.name, float(fm.predict_proba(xt)[0]), panel.at[t, label],
                         int(tr.sum())))
        if verbose and t.month == 1:
            print("  origin", t.date())
    df = pd.DataFrame(rows, columns=["origin_month", "model", "prob", "y", "n_train"])
    return df


def common_scored(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep origins with an observed label that every model scored, so models are compared on
    exactly the same months."""
    lab = preds.dropna(subset=["y"])
    n_models = lab["model"].nunique()
    keep = lab.groupby("origin_month")["model"].nunique()
    keep = keep[keep == n_models].index
    return lab[lab["origin_month"].isin(keep)]


def current_forecast(panel: pd.DataFrame, specs: list[Spec], label: str = "y12_any",
                     embargo: int = C.EMBARGO_DEFAULT) -> pd.DataFrame:
    """Probability for the newest complete month using every label observable today."""
    t = panel.index.max()
    rows = []
    for spec in specs:
        if spec.features and panel.loc[t, list(spec.features)].isna().any():
            continue
        tr = training_mask(panel, t, spec, label, embargo, True)
        fm = fit(spec, panel.loc[tr, list(spec.features)], panel.loc[tr, label])
        xt = panel.loc[[t], list(spec.features)] if spec.features else panel.loc[[t]]
        rows.append((t, spec.name, float(fm.predict_proba(xt)[0]), int(tr.sum())))
    return pd.DataFrame(rows, columns=["origin_month", "model", "prob", "n_train"])
