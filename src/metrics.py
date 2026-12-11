"""Evaluation: AUC, Brier score, calibration table, moving-block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def log_loss_clipped(y, p, eps: float = 1e-4) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(y, p, bins: int = 5) -> pd.DataFrame:
    """Equal-count (quantile) bins; with few independent recessions, fixed-width bins leave most
    bins empty. Observed frequency is the share of months followed by a recession."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(mean_pred=("p", "mean"), obs_freq=("y", "mean"), n=("y", "size"))
    return g.reset_index()


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic recalibration of the forecast: logit(P(y=1)) = a + b * logit(p).
    Perfect calibration is a = 0, b = 1."""
    import statsmodels.api as sm
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    try:
        r = sm.Logit(np.asarray(y, float), sm.add_constant(lp)).fit(disp=0)
        return float(r.params[0]), float(r.params[1])
    except Exception:
        return float("nan"), float("nan")


def summarize(scored: pd.DataFrame, climatology_name: str | None = None) -> pd.DataFrame:
    """One row per model: AUC, Brier, Brier skill vs climatology, log loss, N, positives."""
    rows = []
    clim_brier = None
    if climatology_name and climatology_name in set(scored["model"]):
        c = scored[scored["model"] == climatology_name]
        clim_brier = brier(c["y"], c["prob"])
    for m, g in scored.groupby("model", sort=False):
        b = brier(g["y"], g["prob"])
        rows.append({"model": m, "n_months": len(g), "n_positive": int(g["y"].sum()),
                     "auc": auc(g["y"], g["prob"]), "brier": b,
                     "brier_skill_vs_climatology": (1 - b / clim_brier) if clim_brier else np.nan,
                     "log_loss": log_loss_clipped(g["y"], g["prob"])})
    return pd.DataFrame(rows)


def block_bootstrap(y: np.ndarray, probs: dict[str, np.ndarray], reps: int, block: int,
                    seed: int, baseline: str) -> pd.DataFrame:
    """Moving-block bootstrap over *time* (months stay in order inside blocks, so the strong
    serial correlation of the 12-month label is preserved). Resamples the same blocks for every
    model, so differences vs ``baseline`` are paired. Returns 95% percentile intervals."""
    rng = np.random.default_rng(seed)
    n = len(y)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    stats = {m: {"auc": [], "brier": []} for m in probs}
    diffs = {m: {"auc": [], "brier": []} for m in probs}
    for _ in range(reps):
        starts = rng.integers(0, starts_max + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        a_b, b_b = {}, {}
        for m, p in probs.items():
            pb = p[idx]
            a_b[m], b_b[m] = roc_auc_score(yb, pb), brier(yb, pb)
            stats[m]["auc"].append(a_b[m]); stats[m]["brier"].append(b_b[m])
        for m in probs:
            diffs[m]["auc"].append(a_b[m] - a_b[baseline])
            diffs[m]["brier"].append(b_b[m] - b_b[baseline])
    rows = []
    for m in probs:
        r = {"model": m}
        for k in ("auc", "brier"):
            lo, hi = np.percentile(stats[m][k], [2.5, 97.5])
            r[f"{k}_lo"], r[f"{k}_hi"] = lo, hi
            dl, dh = np.percentile(diffs[m][k], [2.5, 97.5])
            r[f"{k}_diff_vs_base_lo"], r[f"{k}_diff_vs_base_hi"] = dl, dh
        rows.append(r)
    return pd.DataFrame(rows)


def roc_points(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return fpr, tpr
