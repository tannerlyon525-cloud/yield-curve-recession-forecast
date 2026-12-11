"""All charts. Everything is drawn from computed results; nothing is typed in by hand."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C, metrics as X, models as M

NAVY, GOLD, RED, TEAL, GREY, PURPLE = "#0f2f4f", "#c9a227", "#c0533a", "#176b9c", "#7b8794", "#6a4c93"
COLORS = {
    "Probit: 10y-3m spread (NY Fed-style)": NAVY,
    "Probit: 10y-2y spread": TEAL,
    "Probit: spread + credit + Sahm + EBP": GOLD,
    "Logit: spread + credit + Sahm + EBP": PURPLE,
    "Random forest: spread + credit + Sahm + EBP": "#3a8f5b",
    "Gradient boosting: spread + credit + Sahm + EBP": RED,
    "Climatology (training base rate)": GREY,
}
SHORT = {
    "Probit: 10y-3m spread (NY Fed-style)": "Probit, 10y-3m (NY Fed-style)",
    "Probit: 10y-2y spread": "Probit, 10y-2y",
    "Probit: spread + credit + Sahm + EBP": "Probit, 4 predictors",
    "Logit: spread + credit + Sahm + EBP": "Logit, 4 predictors",
    "Random forest: spread + credit + Sahm + EBP": "Random forest, 4 predictors",
    "Gradient boosting: spread + credit + Sahm + EBP": "Gradient boosting, 4 predictors",
    "Climatology (training base rate)": "Climatology (base rate)",
}


def _style():
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100,
                         "axes.grid": True, "grid.alpha": .25, "savefig.bbox": "tight"})


def _shade(ax, usrec: pd.Series, lo, hi):
    u = usrec[(usrec.index >= lo) & (usrec.index <= hi)].fillna(0)
    inrec = (u == 1)
    start = None
    for d, v in inrec.items():
        if v and start is None:
            start = d
        if not v and start is not None:
            ax.axvspan(start, d, color=GREY, alpha=.25, lw=0); start = None
    if start is not None:
        ax.axvspan(start, u.index[-1] + pd.offsets.MonthBegin(1), color=GREY, alpha=.25, lw=0)


def _save(fig, name):
    fig.savefig(C.FIG_DIR / name, dpi=170)
    plt.close(fig)


def fig_hero(panel, preds, usrec):
    p = preds[preds["model"] == M.PRIMARY].set_index("origin_month")["prob"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    lo, hi = panel.index.min(), panel.index.max() + pd.offsets.MonthBegin(1)
    s = panel["spread_10y3m"]
    ax[0].plot(s.index, s, color=NAVY, lw=1.3)
    ax[0].axhline(0, color="black", lw=.8)
    ax[0].fill_between(s.index, s, 0, where=s < 0, color=RED, alpha=.5, lw=0, label="Inverted (< 0)")
    _shade(ax[0], usrec, lo, hi)
    ax[0].set_ylabel("10y - 3m spread (pp)")
    ax[0].set_title("The yield curve inverts before recessions (grey = NBER recession)")
    ax[0].legend(loc="upper right", frameon=False)
    ax[1].plot(p.index, p, color=NAVY, lw=1.6)
    ax[1].set_ylim(-.02, 1.02); ax[1].set_ylabel("P(recession in next 12m)")
    ax[1].set_title("Out-of-sample probit forecast (expanding window, scored from 1990)")
    _shade(ax[1], usrec, lo, hi)
    ax[1].set_xlim(lo, hi)
    fig.tight_layout()
    _save(fig, "01_spread_and_probability.png")


def fig_models(preds, usrec, panel):
    names = [M.PRIMARY, "Probit: spread + credit + Sahm + EBP",
             "Random forest: spread + credit + Sahm + EBP", "Gradient boosting: spread + credit + Sahm + EBP"]
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 7.4), sharex=True)
    lo, hi = pd.Timestamp("1990-01-01"), panel.index.max() + pd.offsets.MonthBegin(1)
    for ax, n in zip(axes, names):
        g = preds[preds["model"] == n].set_index("origin_month")["prob"]
        ax.plot(g.index, g, color=COLORS[n], lw=1.4)
        _shade(ax, usrec, lo, hi)
        ax.set_ylim(-.03, 1.03); ax.set_ylabel("P")
        ax.set_title(SHORT[n], loc="left", fontsize=9.5)
    axes[-1].set_xlim(lo, hi)
    fig.suptitle("Out-of-sample probabilities by model (grey = NBER recession)", fontweight="bold", y=1.0)
    fig.tight_layout()
    _save(fig, "02_model_probabilities.png")


def fig_roc(scored):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m, g in scored.groupby("model", sort=False):
        if m.startswith("Climatology"):
            continue
        f, t = X.roc_points(g["y"], g["prob"])
        ax.plot(f, t, color=COLORS[m], lw=1.6, label=f"{SHORT[m]} (AUC {X.auc(g['y'], g['prob']):.2f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves, out of sample")
    ax.legend(fontsize=7.4, frameon=False, loc="lower right")
    _save(fig, "03_roc.png")


def fig_calibration(scored, cal):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Perfect calibration")
    for m, g in cal.groupby("model", sort=False):
        ax.plot(g["mean_pred"], g["obs_freq"], marker="o", color=COLORS[m], lw=1.5, ms=5, label=SHORT[m])
    ax.set_xlabel("Mean predicted probability (equal-count bin)"); ax.set_ylabel("Observed frequency of recession within 12m")
    ax.set_title("Calibration (5 equal-count bins)")
    ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02)
    ax.legend(fontsize=7.4, frameon=False, loc="upper left")
    p = scored[scored["model"] == M.PRIMARY]["prob"]
    ax2.hist(p, bins=20, range=(0, 1), color=NAVY, alpha=.85)
    ax2.set_xlabel("Predicted probability (primary probit)"); ax2.set_ylabel("Months")
    ax2.set_title("Where the forecasts sit")
    fig.tight_layout()
    _save(fig, "04_calibration.png")


def fig_scores(windows, boot):
    full = windows[windows["window"].str.startswith("1990-2025")]
    full = full[~full["model"].str.startswith("Climatology")].set_index("model")
    b = boot.set_index("model").loc[full.index]
    pre = windows[windows["window"].str.startswith("1990-2021")].set_index("model").loc[full.index]
    clim = windows[(windows["window"].str.startswith("1990-2025")) & windows["model"].str.startswith("Climatology")]["brier"].iloc[0]
    clim_pre = windows[(windows["window"].str.startswith("1990-2021")) & windows["model"].str.startswith("Climatology")]["brier"].iloc[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    y = np.arange(len(full))[::-1]
    labels = [SHORT[m] for m in full.index]
    a1.errorbar(full["auc"], y, xerr=[full["auc"] - b["auc_lo"], b["auc_hi"] - full["auc"]], fmt="o", color=NAVY,
                capsize=3, label="1990-2025 (95% block-bootstrap CI)")
    a1.plot(pre["auc"], y - .18, "D", color=GOLD, label="1990-2021")
    a1.axvline(.5, color=GREY, ls="--", lw=1)
    a1.set_yticks(y); a1.set_yticklabels(labels); a1.set_xlabel("AUC"); a1.set_title("Ranking skill (AUC)")
    a2.errorbar(full["brier"], y, xerr=[full["brier"] - b["brier_lo"], b["brier_hi"] - full["brier"]], fmt="o",
                color=NAVY, capsize=3, label="1990-2025 (95% block-bootstrap CI)")
    a2.plot(pre["brier"], y - .18, "D", color=GOLD, label="1990-2021")
    a2.axvline(clim, color=RED, ls="--", lw=1, label="Climatology, 1990-2025")
    a2.axvline(clim_pre, color=GOLD, ls=":", lw=1.2, label="Climatology, 1990-2021")
    a2.set_yticks(y); a2.set_yticklabels([]); a2.set_xlabel("Brier score (lower is better)")
    a2.set_title("Probability accuracy (Brier)")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    seen = dict(zip(l1 + l2, h1 + h2))
    fig.tight_layout()
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, -0.07))
    _save(fig, "05_scores.png")


def fig_2022(panel, preds, raw, usrec, ep22):
    d = raw["T10Y3M"].dropna()
    d = d[d.index >= "2021-01-01"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, gridspec_kw={"height_ratios": [1, 1, .9]})
    ax[0].plot(d.index, d, color=NAVY, lw=1)
    ax[0].axhline(0, color="black", lw=.8)
    ax[0].fill_between(d.index, d, 0, where=d < 0, color=RED, alpha=.5, lw=0)
    ax[0].set_ylabel("T10Y3M daily (pp)")
    ax[0].set_title("The 2022-24 inversion: deepest in the data since 1981, no NBER recession (as of the data date)")
    for n in [M.PRIMARY, "Probit: spread + credit + Sahm + EBP", "Gradient boosting: spread + credit + Sahm + EBP"]:
        g = preds[(preds["model"] == n) & (preds["origin_month"] >= "2021-01-01")].set_index("origin_month")["prob"]
        ax[1].plot(g.index, g, color=COLORS[n], lw=1.6, label=SHORT[n])
    ax[1].set_ylim(-.03, 1.03); ax[1].set_ylabel("P(recession in 12m)")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    s = panel.loc["2021-01-01":]
    ax[2].plot(s.index, s["sahm"], color=PURPLE, lw=1.5, label="Sahm gap (pp, lagged 1m)")
    ax[2].axhline(0.5, color=PURPLE, ls=":", lw=1)
    ax2 = ax[2].twinx()
    ax2.plot(s.index, s["credit_spread"], color=GOLD, lw=1.5, label="Baa-10y spread (pp)")
    ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax[2].set_ylabel("Sahm gap"); ax2.set_ylabel("Credit spread")
    h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper right")
    ax[2].set_title("The other warning lights stayed mostly quiet (dotted line = 0.5 Sahm trigger)", loc="left", fontsize=9.5)
    for a in ax:
        a.set_xlim(pd.Timestamp("2021-01-01"), panel.index.max() + pd.offsets.MonthBegin(1))
        _shade(a, usrec, pd.Timestamp("2021-01-01"), panel.index.max())
    fig.tight_layout()
    _save(fig, "06_inversion_2022_2024.png")


def fig_episodes(ep):
    e = ep[ep["status"] != "began during a recession"].copy()
    e["label"] = pd.to_datetime(e["first_inverted"]).dt.strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = np.arange(len(e))[::-1]
    cols = [NAVY if s == "recession followed" else (RED if s == "no recession within window" else GREY) for s in e["status"]]
    ax.barh(y, e["months_inverted"], color=cols, alpha=.9)
    for yi, (_, r) in zip(y, e.iterrows()):
        txt = f"recession {int(r['lead_months'])} mo after first inversion" if r["status"] == "recession followed" else (
            "none in 24 months" if r["status"] == "no recession within window" else "pending (<24 months of data)")
        ax.text(r["months_inverted"] + .3, yi, txt, va="center", fontsize=7.6)
    ax.set_yticks(y); ax.set_yticklabels(e["label"])
    ax.set_xlabel("Months with 10y-3m spread below zero"); ax.set_xlim(0, e["months_inverted"].max() + 14)
    ax.set_title("Every inversion since 1966 (pre-1982 spread is spliced; see README)")
    ax.grid(axis="y", alpha=0)
    _save(fig, "07_inversion_episodes.png")


def fig_current(cur, curve, panel):
    c = cur[~cur["model"].str.startswith("Climatology")]
    base = cur[cur["model"].str.startswith("Climatology")]["prob"].iloc[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(c))[::-1]
    a1.barh(y, c["prob"], color=[COLORS[m] for m in c["model"]])
    for yi, p in zip(y, c["prob"]):
        a1.text(p + .005, yi, f"{p:.1%}", va="center", fontsize=8.5)
    a1.axvline(base, color=GREY, ls="--", lw=1, label=f"Historical base rate {base:.1%}")
    a1.set_yticks(y); a1.set_yticklabels([SHORT[m] for m in c["model"]])
    a1.set_xlim(0, max(.4, c["prob"].max() * 1.35)); a1.set_xlabel("P(recession starts within 12 months)")
    a1.set_title(f"Forecast made in {panel.index.max():%B %Y}")
    a1.legend(frameon=False, fontsize=8)
    grid = np.linspace(-3, 3, 121)
    from . import backtest as B
    spec = M.default_specs()[0]
    tr = B.training_mask(panel, panel.index.max(), spec, "y12_any", C.EMBARGO_DEFAULT, True)
    fm = M.fit(spec, panel.loc[tr, list(spec.features)], panel.loc[tr, "y12_any"])
    a2.plot(grid, fm.predict_proba(pd.DataFrame({"spread_10y3m": grid})), color=NAVY, lw=2)
    cur_s = panel["spread_10y3m"].iloc[-1]
    a2.axvline(cur_s, color=RED, lw=1.2)
    a2.scatter([cur_s], [float(c.iloc[0]["prob"])], color=RED, zorder=5)
    a2.annotate(f"now: {cur_s:+.2f} pp", (cur_s, c.iloc[0]["prob"]), xytext=(cur_s + .3, .45), fontsize=8.5, color=RED)
    a2.axvline(0, color="black", lw=.8)
    a2.set_xlabel("10y - 3m spread (pp)"); a2.set_ylabel("P(recession within 12m)")
    a2.set_title("Probit link: spread to probability")
    fig.tight_layout()
    _save(fig, "08_current_probability.png")


def make_all(panel, preds, scored, cal, boot, cur, curve, ep, raw):
    from . import analysis as A
    _style()
    usrec = raw["USREC"].resample("MS").mean()
    windows = pd.read_csv(C.RESULTS_DIR / "scores_by_window.csv")
    import json
    e22 = json.loads((C.RESULTS_DIR / "summary.json").read_text())["episode_2022"] if (C.RESULTS_DIR / "summary.json").exists() else {}
    fig_hero(panel, preds, usrec)
    fig_models(preds, usrec, panel)
    fig_roc(scored)
    fig_calibration(scored, cal)
    fig_scores(windows, boot)
    fig_2022(panel, preds, raw, usrec, e22)
    fig_episodes(ep)
    fig_current(cur, curve, panel)
