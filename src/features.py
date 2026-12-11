"""Build the monthly modelling panel: predictors, recession labels, sample flags.

Conventions
-----------
* Daily series are averaged within the calendar month (NY Fed convention).
* The origin month ``t`` is the month in which the forecast is made. Features use only
  information available by the end of month ``t``. Labour-market (Sahm) and excess-bond-premium
  (EBP) data are published after month-end, so they enter with a one-month lag.
* ``y12_any[t] = 1`` if the NBER indicator is 1 in *any* of months t+1 ... t+12.
  ``y12_point[t] = USREC[t+12]`` is the original NY Fed target (recession *at* t+12).
  Both are NaN when the future window is not fully observed (right-censored).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def to_month_start(s: pd.Series) -> pd.Series:
    """Average to calendar months, indexed by first day of the month."""
    return s.resample("MS").mean()


def monthly_mean(daily: pd.Series) -> pd.Series:
    return daily.dropna().resample("MS").mean()


def spliced(primary: pd.Series, backfill: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Use ``primary`` wherever it exists, ``backfill`` before its first observation.
    Returns (series, overlap_difference) so the quality of the splice can be reported."""
    first = primary.dropna().index.min()
    out = primary.combine_first(backfill[backfill.index < first])
    overlap = (primary - backfill).dropna()
    return out, overlap


def sahm_indicator(unrate: pd.Series) -> pd.Series:
    """Sahm (2019) rule: 3-month average unemployment minus the minimum of that average over
    the previous 12 months (excluding the current month)."""
    # BLS never published the October 2025 rate (federal shutdown). A strict 3-month window would
    # blank out ~15 months, so averages use the months that exist (min 2 of 3) and the 12-month
    # minimum needs at least 10 observations.
    ur3 = unrate.rolling(3, min_periods=2).mean()
    prior_min = ur3.shift(1).rolling(12, min_periods=10).min()
    out = ur3 - prior_min
    return out.where(unrate.notna() | unrate.shift(1).notna())


def make_labels(usrec: pd.Series, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Forward-looking recession labels from the monthly NBER indicator."""
    usrec = usrec.astype(float)
    fwd = pd.concat([usrec.shift(-k) for k in range(1, horizon + 1)], axis=1)
    any_ = fwd.max(axis=1, skipna=False)          # NaN if any future month unobserved
    any_ = any_.where(fwd.notna().all(axis=1))
    return pd.DataFrame({
        "in_recession": usrec,
        "y12_any": any_,
        "y12_point": usrec.shift(-horizon),
    })


def complete_months(daily_last_obs: pd.Timestamp) -> pd.Timestamp:
    """Last *complete* month given the last daily observation date. The month containing the
    as-of date is treated as complete only if the as-of date is within 3 days of month-end."""
    month_start = daily_last_obs.to_period("M").to_timestamp()
    month_end = month_start + pd.offsets.MonthEnd(0)
    if (month_end - daily_last_obs).days <= 3:
        return month_start
    return month_start - pd.offsets.MonthBegin(1)


def build_panel(raw: dict[str, pd.Series]) -> tuple[pd.DataFrame, dict]:
    """Return (panel, diagnostics). The panel is indexed by origin month (month start)."""
    t3m_m = monthly_mean(raw["T10Y3M"])
    gs10, tb3 = to_month_start(raw["GS10"]), to_month_start(raw["TB3MS"])
    spread3m, ov1 = spliced(t3m_m, gs10 - tb3)

    spread2y = monthly_mean(raw["T10Y2Y"])

    baa10y_m = monthly_mean(raw["BAA10Y"])
    baa = to_month_start(raw["BAA"])
    credit, ov2 = spliced(baa10y_m, baa - gs10)

    unrate = to_month_start(raw["UNRATE"])
    sahm = sahm_indicator(unrate)
    sahm_fred = to_month_start(raw["SAHMREALTIME"])
    ov3 = (sahm - sahm_fred).dropna()

    ebp = to_month_start(raw["EBP"])

    usrec = to_month_start(raw["USREC"])
    labels = make_labels(usrec)

    idx = pd.date_range(spread3m.index.min(), spread3m.index.max().to_period("M").to_timestamp()
                        + pd.offsets.MonthBegin(1), freq="MS")
    sahm, ebp = sahm.reindex(idx), ebp.reindex(idx)   # so .shift(1) can reach the newest month
    panel = pd.DataFrame({
        "spread_10y3m": spread3m,
        "spread_10y2y": spread2y,
        "credit_spread": credit,
        # publication lag: unemployment and EBP for month t-1 are what is known at the end of t
        "sahm": sahm.shift(1),
        "ebp": ebp.shift(1),
    })
    # Add the *observation* month so users can see which data month feeds the lagged variables
    panel = panel.join(labels, how="left")
    panel = panel.loc[panel["spread_10y3m"].first_valid_index():]   # first usable month: Apr 1953

    as_of_daily = max(raw["T10Y3M"].dropna().index.max(), raw["T10Y2Y"].dropna().index.max())
    last_month = complete_months(as_of_daily)
    panel = panel.loc[: last_month]
    panel.index.name = "origin_month"

    diag = {
        "daily_as_of": str(as_of_daily.date()),
        "last_complete_month": str(last_month.date()),
        "usrec_last_month": str(usrec.dropna().index.max().date()),
        "unrate_last_month": str(unrate.dropna().index.max().date()),
        "ebp_last_month": str(ebp.dropna().index.max().date()),
        "splice_10y3m_overlap_n": int(len(ov1)),
        "splice_10y3m_overlap_mean_abs_diff_pp": float(ov1.abs().mean()),
        "splice_10y3m_overlap_corr": float(np.corrcoef(
            t3m_m.reindex(ov1.index), (gs10 - tb3).reindex(ov1.index))[0, 1]),
        "splice_credit_overlap_n": int(len(ov2)),
        "splice_credit_overlap_mean_abs_diff_pp": float(ov2.abs().mean()),
        "sahm_vs_fred_n": int(len(ov3)),
        "sahm_vs_fred_max_abs_diff_pp": float(ov3.abs().max()),
        "sahm_vs_fred_mean_abs_diff_pp": float(ov3.abs().mean()),
        "unrate_missing_months": [str(d.date()) for d in
                                  unrate.index[unrate.isna() & (unrate.index > "2000-01-01")]],
    }
    return panel, diag


def modelling_sample(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rows with every requested feature observed."""
    return panel.dropna(subset=features)
