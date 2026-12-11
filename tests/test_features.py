"""Unit tests for label construction and feature engineering (synthetic fixtures only; the
numbers here are test constants, not research data)."""
import numpy as np
import pandas as pd

from src import features as F


def _idx(n, start="2000-01-01"):
    return pd.date_range(start, periods=n, freq="MS")


def test_labels_any_vs_point_and_censoring():
    rec = pd.Series(0.0, index=_idx(30))
    rec.iloc[20:23] = 1.0                       # recession in months 20..22
    lab = F.make_labels(rec, horizon=12)
    # origin 8 looks at months 9..20 -> includes month 20 -> 1
    assert lab["y12_any"].iloc[8] == 1
    # origin 7 looks at 8..19 -> no recession -> 0
    assert lab["y12_any"].iloc[7] == 0
    # point target: origin 8 -> month 20 -> 1, but origin 10 -> month 22 -> 1, origin 11 -> 23 -> 0
    assert lab["y12_point"].iloc[8] == 1 and lab["y12_point"].iloc[11] == 0
    # right-censoring: last 12 origins have no complete window
    assert lab["y12_any"].iloc[-12:].isna().all()
    assert lab["y12_any"].iloc[:-12].notna().all()


def test_sahm_indicator_matches_definition():
    ur = pd.Series([4.0] * 15 + [4.0, 4.4, 4.8, 5.2], index=_idx(19))
    s = F.sahm_indicator(ur)
    # last month: 3m avg = (4.4+4.8+5.2)/3 = 4.8 ; min of prior-12 3m averages = 4.0 -> 0.8
    assert np.isclose(s.iloc[-1], 0.8)
    assert np.isclose(s.iloc[14], 0.0)


def test_sahm_survives_one_missing_month():
    ur = pd.Series(4.0, index=_idx(30))
    ur.iloc[20] = np.nan
    s = F.sahm_indicator(ur)
    assert s.iloc[21:].notna().all()


def test_splice_prefers_primary_and_reports_overlap():
    idx = _idx(10)
    primary = pd.Series([np.nan] * 4 + [1.0] * 6, index=idx)
    backfill = pd.Series(0.5, index=idx)
    out, overlap = F.spliced(primary, backfill)
    assert (out.iloc[:4] == 0.5).all() and (out.iloc[4:] == 1.0).all()
    assert len(overlap) == 6 and np.allclose(overlap, 0.5)


def test_complete_month_logic():
    assert F.complete_months(pd.Timestamp("2026-12-08")) == pd.Timestamp("2026-11-01")
    assert F.complete_months(pd.Timestamp("2026-11-30")) == pd.Timestamp("2026-11-01")
    assert F.complete_months(pd.Timestamp("2026-11-28")) == pd.Timestamp("2026-11-01")
