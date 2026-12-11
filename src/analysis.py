"""Higher-level analysis: inversion history, the 2022-24 episode, current forecast, robustness."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import backtest as B, config as C, metrics as X, models as M


# ---------------------------------------------------------------- inversion history
def recession_starts(usrec: pd.Series) -> list[pd.Timestamp]:
    u = usrec.dropna().astype(int)
    return list(u.index[(u == 1) & (u.shift(1, fill_value=0) == 0)])


def inversion_episodes(spread: pd.Series, usrec: pd.Series, as_of: pd.Timestamp,
                       window: int = 24, max_gap: int = 2) -> pd.DataFrame:
    """Runs of consecutive months with a negative 10y-3m spread, and what followed.

    ``lead_months`` = months from the first inverted month to the next NBER recession start.
    ``followed_within_window`` is False only if no recession started within ``window`` months
    *and* enough time has passed to know (otherwise 'pending')."""
    s = spread.dropna()
    starts = recession_starts(usrec)
    last_usrec = usrec.dropna().index.max()
    in_rec = usrec.reindex(s.index).fillna(0)
    # 1. runs of consecutive negative months
    runs, cur = [], []
    for d_, v in s.items():
        if v < 0:
            cur.append(d_)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    # 2. bridge runs separated by at most `max_gap` non-inverted months into one regime
    merged = []
    for r in runs:
        if merged:
            gap = (r[0].year - merged[-1][-1].year) * 12 + r[0].month - merged[-1][-1].month - 1
            if gap <= max_gap:
                merged[-1].extend(r); continue
        merged.append(list(r))
    rows = []
    for r in merged:
        g = s.loc[r]
        first, last = r[0], r[-1]
        nxt = [x for x in starts if x > first]
        lead = (nxt[0].year - first.year) * 12 + nxt[0].month - first.month if nxt else np.nan
        horizon_end = first + pd.DateOffset(months=window)
        if in_rec.loc[first] == 1:
            status = "began during a recession"
        elif not np.isnan(lead) and lead <= window:
            status = "recession followed"
        elif horizon_end > last_usrec:
            status = "pending"
        else:
            status = "no recession within window"
        rows.append({"first_inverted": first.date(), "last_inverted": last.date(),
                     "months_span": (last.year - first.year) * 12 + last.month - first.month + 1,
                     "months_inverted": len(r), "min_spread_pp": float(g.min()),
                     "next_recession_start": nxt[0].date() if nxt else None,
                     "lead_months": lead, "status": status})
    return pd.DataFrame(rows)


def episode_2022(panel: pd.DataFrame, preds: pd.DataFrame, daily_t10y3m: pd.Series,
                 primary: str = M.PRIMARY) -> dict:
    """Facts about the 2022-24 inversion, all computed from the data."""
    s = panel["spread_10y3m"]
    inv_all = s[(s.index >= "2022-01-01") & (s < 0)]
    first = inv_all.index.min()
    # the main run: consecutive negative months starting at `first` (bridging gaps <= 2 months)
    run_end = first
    for d_ in s[s.index > first].index:
        if (d_ - run_end).days > 95:       # more than two skipped months -> run over
            break
        if s[d_] < 0:
            run_end = d_
    inv = s[(s.index >= first) & (s.index <= run_end) & (s < 0)]
    last = run_end
    # first contiguous run starting at `first`
    d = daily_t10y3m.dropna()
    d = d[d.index >= "2022-01-01"]
    neg_d = d[d < 0]
    p = preds[preds["model"] == primary].set_index("origin_month")["prob"]
    p22 = p[p.index >= "2022-01-01"]
    out = {
        "first_inverted_month": str(first.date()),
        "last_inverted_month_in_run": str(last.date()),
        "n_inverted_months_in_run": int(len(inv)),
        "n_inverted_months_since_2022_all": int(len(inv_all)),
        "deepest_monthly_spread_pp": float(inv.min()),
        "deepest_monthly_spread_month": str(inv.idxmin().date()),
        "first_inverted_trading_day": str(neg_d.index.min().date()),
        "deepest_daily_spread_pp": float(neg_d.min()),
        "deepest_daily_date": str(neg_d.idxmin().date()),
        "peak_prob_primary": float(p22.max()), "peak_prob_month": str(p22.idxmax().date()),
        "months_prob_above_50": int((p22 > 0.5).sum()),
        "months_prob_above_90": int((p22 > 0.9).sum()),
        "first_month_prob_above_50": str(p22[p22 > 0.5].index.min().date()),
        "last_month_prob_above_50": str(p22[p22 > 0.5].index.max().date()),
        "months_since_first_inversion_to_asof": int(
            (panel.index.max().year - first.year) * 12 + panel.index.max().month - first.month),
        "max_sahm_since_2022": float(panel.loc["2022-01-01":, "sahm"].max()),
        "max_sahm_month": str(panel.loc["2022-01-01":, "sahm"].idxmax().date()),
        "max_credit_spread_since_2022": float(panel.loc["2022-01-01":, "credit_spread"].max()),
        "max_credit_spread_month": str(panel.loc["2022-01-01":, "credit_spread"].idxmax().date()),
        "max_ebp_since_2022": float(panel.loc["2022-01-01":, "ebp"].max()),
        "max_ebp_month": str(panel.loc["2022-01-01":, "ebp"].idxmax().date()),
        "max_unrate_note": "see UNRATE",
        "recession_starts_since_2021": [str(r.date()) for r in
                                        recession_starts(panel["in_recession"]) if r > pd.Timestamp("2021-01-01")],
    }
    return out


# ---------------------------------------------------------------- current forecast
def current_probabilities(panel: pd.DataFrame) -> pd.DataFrame:
    return B.current_forecast(panel, M.default_specs())


def probit_curve(panel: pd.DataFrame, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Implied P(recession within 12m) for a grid of 10y-3m spreads, using the primary probit
    trained on every label observable today (the model behind the headline number)."""
    spec = M.default_specs()[0]
    tr = B.training_mask(panel, panel.index.max(), spec, "y12_any", C.EMBARGO_DEFAULT, True)
    X_, y_ = panel.loc[tr, list(spec.features)], panel.loc[tr, "y12_any"]
    fm = M.fit(spec, X_, y_)
    grid = np.arange(-3.0, 3.01, 0.5) if grid is None else grid
    pr = fm.predict_proba(pd.DataFrame({"spread_10y3m": grid}))
    return pd.DataFrame({"spread_10y3m_pp": grid, "prob": pr})


def current_probit_coefficients(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for spec in M.default_specs():
        if spec.kind != "probit":
            continue
        tr = B.training_mask(panel, panel.index.max(), spec, "y12_any", C.EMBARGO_DEFAULT, True)
        out[spec.name] = M.probit_table(panel.loc[tr, list(spec.features)], panel.loc[tr, "y12_any"])
        out[spec.name].attrs["train_start"] = str(panel.index[tr].min().date())
        out[spec.name].attrs["train_end"] = str(panel.index[tr].max().date())
        out[spec.name].attrs["n_positive"] = int(panel.loc[tr, "y12_any"].sum())
    return out


# ---------------------------------------------------------------- evaluation helpers
def eval_windows(scored: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Full OOS sample and two sub-windows used to show how the 2020 and 2022-24 episodes move
    the scores."""
    d = scored["origin_month"]
    return {
        "1990-2025 (all scored origins)": scored,
        "1990-2021 (before the 2022-24 inversion)": scored[d < "2022-01-01"],
        "1990-2018 (also before COVID)": scored[d < "2019-01-01"],
        "2022-2025 origins only (no recession followed)": scored[d >= "2022-01-01"],
    }


def score_windows(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for w, df in eval_windows(scored).items():
        s = X.summarize(df, "Climatology (training base rate)")
        s["window"] = w
        rows.append(s)
    out = pd.concat(rows, ignore_index=True)
    # AUC of a slowly drifting base rate is not a meaningful skill measure
    out.loc[out["model"].str.startswith("Climatology"), "auc"] = np.nan
    return out


def bootstrap_table(scored: pd.DataFrame) -> pd.DataFrame:
    pv = scored.pivot(index="origin_month", columns="model", values="prob").sort_index()
    y = scored.drop_duplicates("origin_month").set_index("origin_month").loc[pv.index, "y"].values
    probs = {m: pv[m].values for m in pv.columns}
    out = X.block_bootstrap(y, probs, C.BOOT_REPS, C.BOOT_BLOCK, C.RANDOM_STATE, M.PRIMARY)
    clim = out["model"].str.startswith("Climatology")
    out.loc[clim, [c for c in out.columns if c.startswith("auc")]] = np.nan   # AUC undefined for base rate
    return out


def calibration_all(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tabs, slopes = [], []
    for m, g in scored.groupby("model", sort=False):
        if m.startswith("Climatology"):
            continue
        t = X.calibration_table(g["y"], g["prob"], C.CALIB_BINS)
        t["model"] = m
        tabs.append(t)
        a, b = X.calibration_slope_intercept(g["y"].values, g["prob"].values)
        slopes.append({"model": m, "cal_intercept": a, "cal_slope": b})
    return pd.concat(tabs, ignore_index=True), pd.DataFrame(slopes)


# ---------------------------------------------------------------- robustness
def robustness(panel: pd.DataFrame) -> pd.DataFrame:
    """Cheap re-runs (probit / logit / climatology only) with other definitions."""
    sp = M.default_specs()
    primary, multi, clim = sp[0], sp[2], sp[-1]
    long_spec = M.Spec("Probit: 10y-3m spread, trained from 1953", "probit",
                       tuple(C.FEATURES_SPREAD), train_start=None)
    rows = []

    def run(name, specs, **kw):
        preds = B.run_backtest(panel, specs, **kw)
        sc = B.common_scored(preds)
        s = X.summarize(sc, clim.name if any(x.name == clim.name for x in specs) else None)
        s["variant"] = name
        rows.append(s)

    run("Baseline definition (any recession in t+1..t+12, embargo 12m)", [primary, multi, clim])
    run("Embargo 24m (assume NBER dating lag of two years)", [primary, multi, clim],
        embargo=C.EMBARGO_ROBUST)
    run("NY Fed target: recession exactly at t+12, all months", [primary, multi, clim],
        label="y12_point", expansion_only=False)
    run("Long sample: spread-only probit trained from 1953, scored from 1970",
        [long_spec, clim], eval_start="1970-01-01")
    out = pd.concat(rows, ignore_index=True)
    out.loc[out["model"].str.startswith("Climatology"), "auc"] = np.nan
    return out
