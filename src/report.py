"""Generate README.md and the research note from the saved results - no number is typed by hand."""
from __future__ import annotations

import json
import subprocess

import pandas as pd

from . import config as C
from .plots import SHORT

R = C.RESULTS_DIR


def _pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def _md_table(df: pd.DataFrame, floatfmt: dict[str, str] | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("n/a" if pd.isna(v) else format(v, floatfmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _load():
    S = json.loads((R / "summary.json").read_text())
    return dict(
        S=S,
        win=pd.read_csv(R / "scores_by_window.csv"),
        boot=pd.read_csv(R / "bootstrap_ci.csv"),
        slopes=pd.read_csv(R / "calibration_slopes.csv"),
        rob=pd.read_csv(R / "robustness.csv"),
        cur=pd.read_csv(R / "current_probabilities.csv"),
        curve=pd.read_csv(R / "probit_curve.csv"),
        coef=pd.read_csv(R / "probit_coefficients.csv"),
        ep=pd.read_csv(R / "inversion_episodes.csv"),
        panel=pd.read_csv(R / "panel.csv", parse_dates=["origin_month"]).set_index("origin_month"),
        preds=pd.read_csv(R / "oos_predictions.csv", parse_dates=["origin_month"]),
    )


PRIMARY = "Probit: 10y-3m spread (NY Fed-style)"
FULLP = "Probit: spread + credit + Sahm + EBP"
GBM = "Gradient boosting: spread + credit + Sahm + EBP"
RF = "Random forest: spread + credit + Sahm + EBP"
CLIM = "Climatology (training base rate)"


def _score_table(win, window_prefix, boot=None):
    w = win[win["window"].str.startswith(window_prefix)].copy()
    w["Model"] = w["model"].map(SHORT)
    cols = {"Model": "Model", "auc": "AUC", "brier": "Brier", "brier_skill_vs_climatology": "Brier skill vs base rate",
            "log_loss": "Log loss", "n_months": "Months", "n_positive": "Months followed by recession"}
    t = w[list(cols)].rename(columns=cols)
    if boot is not None:
        b = boot.set_index("model")
        def ci(m, k):
            if pd.isna(b.loc[m, f"{k}_lo"]):
                return "n/a"
            return f"[{b.loc[m, f'{k}_lo']:.2f}, {b.loc[m, f'{k}_hi']:.2f}]"
        t.insert(2, "AUC 95% CI", [ci(m, "auc") for m in w["model"]])
        t.insert(4, "Brier 95% CI", [ci(m, "brier") for m in w["model"]])
    t["Brier skill vs base rate"] = t["Brier skill vs base rate"].map(lambda v: f"{v:+.0%}" if v == v else "n/a")
    for c in ("AUC", "Brier", "Log loss"):
        t[c] = t[c].map(lambda v: f"{v:.3f}" if v == v else "n/a")
    return t


def build():
    d = _load()
    S, win, boot, rob, cur, ep, panel, preds = d["S"], d["win"], d["boot"], d["rob"], d["cur"], d["ep"], d["panel"], d["preds"]
    D, E = S["data"], S["episode_2022"]
    asof_month = pd.Timestamp(D["last_complete_month"])
    as_of = D["daily_as_of"]
    curd = cur.set_index("model")["prob"]
    last = panel.iloc[-1]
    w_all = win[win["window"].str.startswith("1990-2025")].set_index("model")
    w_pre = win[win["window"].str.startswith("1990-2021")].set_index("model")
    w_post = win[win["window"].str.startswith("2022-2025")].set_index("model")
    w_18 = win[win["window"].str.startswith("1990-2018")].set_index("model")
    sc_ = preds.dropna(subset=["y"])
    reb = sc_[(sc_["origin_month"] >= "2020-05-01") & (sc_["origin_month"] <= "2021-12-01")]
    reb_b = reb.assign(se=(reb["prob"] - reb["y"]) ** 2).groupby("model")["se"].mean()
    reb_n = reb[reb["model"] == PRIMARY]["origin_month"].nunique()
    b = boot.set_index("model")
    slopes = d["slopes"].set_index("model")
    n_oos, n_pos = S["n_oos_months"], S["n_oos_positive_months"]
    base_rate = float(preds[preds["model"] == CLIM].sort_values("origin_month")["prob"].iloc[-1])
    cur_base = curd[CLIM]

    # episode statistics
    done = ep[ep["status"].isin(["recession followed", "no recession within window"]) &
              (ep["months_inverted"] >= 3)]
    n_done = len(done); n_hit = int((done["status"] == "recession followed").sum())
    lead_max = int(done.loc[done["status"] == "recession followed", "lead_months"].max()); lead_min = int(done.loc[done["status"] == "recession followed", "lead_months"].min())
    lead_med = float(done.loc[done["status"] == "recession followed", "lead_months"].median())

    misses = done[done["status"] == "no recession within window"]
    miss_txt = " and ".join(f"{pd.Timestamp(r):%Y-%m}" for r in misses["first_inverted"])
    cal = pd.read_csv(R / "calibration_bins.csv")
    top = cal[(cal["model"] == PRIMARY) & (cal["bin"] == cal["bin"].max())].iloc[0]
    cal_sentence = (f"The highest-probability bin of the primary probit forecast {_pct(top['mean_pred'], 0)} on average and was "
                    f"followed by a recession {_pct(top['obs_freq'], 0)} of the time ({int(top['n'])} months), the 2022-24 false alarm included.")
    coef = d["coef"]
    cp = coef[coef["model"] == PRIMARY].set_index("term")
    cm = coef[coef["model"] == FULLP].set_index("term")
    probit0 = float(d["curve"].loc[(d["curve"]["spread_10y3m_pp"] - 0).abs().idxmin(), "prob"])
    probit_m15 = float(d["curve"].loc[(d["curve"]["spread_10y3m_pp"] + 1.5).abs().idxmin(), "prob"])

    headline = (
        f"**As of {as_of} (latest daily FRED observation; forecast origin {asof_month:%B %Y}, the last complete month), "
        f"the NY Fed-style probit puts the probability that a US recession starts within the next 12 months at "
        f"{_pct(curd[PRIMARY])}.** The 10y-3m spread averaged {last['spread_10y3m']:+.2f} pp in {asof_month:%B %Y} "
        f"(latest daily T10Y3M: {S['latest_daily_t10y3m']['value']:+.2f} pp on {S['latest_daily_t10y3m']['date']}). "
        f"The four-predictor probit gives {_pct(curd[FULLP])}, the random forest {_pct(curd[RF])} and gradient boosting "
        f"{_pct(curd[GBM])}. For reference, a recession began within 12 months of {_pct(cur_base)} of all expansion "
        f"months in the training data, so the curve is **not** currently flashing an elevated risk."
    )

    findings = f"""1. **The term spread ranks months well out of sample.** Scored from {S['oos_first_origin'][:7]} to {S['oos_last_labelled_origin'][:7]} ({n_oos} monthly forecasts, {n_pos} of them followed by a recession within 12 months, across four recessions: 1990, 2001, 2008, 2020), the simple probit has AUC **{w_all.loc[PRIMARY,'auc']:.2f}** (95% block-bootstrap CI {b.loc[PRIMARY,'auc_lo']:.2f}-{b.loc[PRIMARY,'auc_hi']:.2f}).
2. **Over the full sample nothing I added beat it.** Probit, logit, random forest and gradient boosting on four predictors (spread, Baa credit spread, Sahm gap, excess bond premium) scored AUC {w_all.loc[FULLP,'auc']:.2f} / {w_all.loc['Logit: spread + credit + Sahm + EBP','auc']:.2f} / {w_all.loc[RF,'auc']:.2f} / {w_all.loc[GBM,'auc']:.2f} (probit / logit / RF / GBM) against {w_all.loc[PRIMARY,'auc']:.2f}. Through 2018 the four-predictor probit was slightly *better* than the spread alone (AUC {w_18.loc[FULLP,'auc']:.2f} vs {w_18.loc[PRIMARY,'auc']:.2f}; Brier {w_18.loc[FULLP,'brier']:.3f} vs {w_18.loc[PRIMARY,'brier']:.3f}), then lost that edge after 2019: in the {reb_n} months after the 2020 recession ended (May 2020 to December 2021) the Sahm gap was still huge, and the four-predictor probit's Brier there is {reb_b[FULLP]:.3f} against {reb_b[PRIMARY]:.3f} for the spread-only probit. The bootstrap intervals overlap heavily; with four recessions out of sample this is a statement about what the data cannot distinguish, not proof that the extra predictors are useless.
3. **The probabilities are overconfident and the 2022-24 inversion is why.** Before 2022 the primary probit beat the base-rate forecast on Brier score by {w_pre.loc[PRIMARY,'brier_skill_vs_climatology']:.0%} (Brier {w_pre.loc[PRIMARY,'brier']:.3f} vs {w_pre.loc[CLIM,'brier']:.3f}). Over the full sample it is *worse* than the base rate ({w_all.loc[PRIMARY,'brier']:.3f} vs {w_all.loc[CLIM,'brier']:.3f}), because the curve inverted deeply in 2022-24 and no NBER recession followed (as of {as_of}). The calibration slope is {slopes.loc[PRIMARY,'cal_slope']:.2f} (1.00 = perfectly calibrated).
4. **Current reading:** {_pct(curd[PRIMARY])} (probit), range {_pct(min(curd[[m for m in curd.index if m != CLIM]]))}-{_pct(max(curd[[m for m in curd.index if m != CLIM]]))} across the six models."""

    # 2022-24 discussion
    e22 = f"""The 10y-3m spread first averaged below zero in **{pd.Timestamp(E['first_inverted_month']):%B %Y}** (first inverted trading day {E['first_inverted_trading_day']}) and stayed inverted for **{E['n_inverted_months_in_run']} months** through {pd.Timestamp(E['last_inverted_month_in_run']):%B %Y}. The deepest daily reading was **{E['deepest_daily_spread_pp']:+.2f} pp on {E['deepest_daily_date']}**. The out-of-sample probit rose above 50% in {pd.Timestamp(E['first_month_prob_above_50']):%B %Y}, peaked at {_pct(E['peak_prob_primary'])} in {pd.Timestamp(E['peak_prob_month']):%B %Y}, and stayed above 50% for **{E['months_prob_above_50']} months** (above 90% for {E['months_prob_above_90']}). **As of {as_of} the NBER has not dated any recession beginning after 2020** (USREC is 0 through {D['usrec_last_month'][:7]}). That is {E['months_since_first_inversion_to_asof']} months after the first inversion; the longest lag from first inversion to recession start in the sample was {lead_max} months.

**What it implies, in order of how well the data support it:**

- *The model was overconfident, and that is a measurable fact, not an opinion.* Origins from January 2022 to the last labelled month (all followed by no recession) have a Brier score of {w_post.loc[PRIMARY,'brier']:.3f} for the primary probit against {w_post.loc[CLIM,'brier']:.3f} for the base rate. Adding the credit spread, Sahm gap and excess bond premium did not fix this ({w_post.loc[FULLP,'brier']:.3f} for the four-predictor probit, {w_post.loc[GBM,'brier']:.3f} for gradient boosting), because a spread of {E['deepest_monthly_spread_pp']:+.2f} pp (monthly average, {pd.Timestamp(E['deepest_monthly_spread_month']):%B %Y}) dominates every specification.
- *The other warning lights stayed quiet.* The credit spread peaked at {E['max_credit_spread_since_2022']:.2f} pp ({pd.Timestamp(E['max_credit_spread_month']):%B %Y}) and the excess bond premium peaked at {E['max_ebp_since_2022']:+.2f} ({pd.Timestamp(E['max_ebp_month']):%B %Y}). The Sahm gap peaked at {E['max_sahm_since_2022']:.2f} pp on {(pd.Timestamp(E['max_sahm_month']) - pd.DateOffset(months=1)):%B %Y} unemployment data (the model sees it one month later), i.e. it crossed the 0.5 pp trigger once, and no recession was dated.
- *History is thin where it matters.* {n_done} inversion episodes of three months or more since 1966 have had time to resolve; {n_hit} were followed by a recession starting within 24 months, with lags of {lead_min}-{lead_max} months (median {lead_med:.0f}). The exceptions, by first month of inversion, are {miss_txt}. The probit's slope at deep inversions is pinned down by a handful of episodes (1973, 1978-80, 1980-81), which is why a {E['deepest_monthly_spread_pp']:+.2f} pp reading produced probabilities near 100%.
- *Two readings the data cannot separate yet.* Either this is a false positive of the type 1966 was (a soft landing), or the lag is unusually long. With one episode, I cannot tell the two apart. The current {_pct(curd[PRIMARY])} says the curve itself is no longer signalling, not that a delayed recession has been ruled out. NBER dating also arrives with a lag of up to roughly a year, so the final months of labels are provisional.
- *Hypotheses I did not test.* Explanations commonly offered include inversion driven by rapid policy-rate increases at the short end rather than by expected cuts, a compressed term premium on the 10-year, and unusually resilient labour and corporate balance sheets. A near-term forward spread (Engstrom and Sharpe, 2019) is one candidate fix; it needs data this project does not use.

**Practical takeaway:** treat the yield-curve probability as one input on the *direction* of recession risk, not as a timing tool. In this episode it stayed above 50% for {E['months_prob_above_50']} months without a recession, after beating the base rate by {w_pre.loc[PRIMARY,'brier_skill_vs_climatology']:.0%} on Brier score through 2021."""

    sens = rob.copy()
    sens["Model"] = sens["model"].map(lambda m: SHORT.get(m, m))
    sens = sens[~sens["model"].str.startswith("Climatology")]
    clim_by_var = rob[rob["model"].str.startswith("Climatology")].set_index("variant")["brier"]
    sens["Base-rate Brier"] = sens["variant"].map(clim_by_var)
    sens_t = sens[["variant", "Model", "auc", "brier", "Base-rate Brier", "n_months", "n_positive"]].rename(
        columns={"variant": "Variant", "auc": "AUC", "brier": "Brier", "n_months": "Months", "n_positive": "Positive months"})

    cur_t = cur[cur["model"] != CLIM].copy()
    cur_t["Model"] = cur_t["model"].map(SHORT)
    cur_t["P(recession within 12m)"] = cur_t["prob"].map(lambda v: _pct(v))
    cur_t["Training months"] = cur_t["n_train"]
    cur_t = cur_t[["Model", "P(recession within 12m)", "Training months"]]

    coef_p = cm.reset_index()[["term", "coef", "se_hac", "z", "p"]].rename(
        columns={"term": "Term", "coef": "Coefficient", "se_hac": "HAC s.e.", "z": "z", "p": "p-value"})
    ep_t = ep.copy()
    ep_t = ep_t[["first_inverted", "last_inverted", "months_inverted", "min_spread_pp", "next_recession_start", "lead_months", "status"]]
    ep_t.columns = ["First inverted", "Last inverted", "Months < 0", "Min spread (pp)", "Next recession start", "Lead (months)", "Outcome"]
    ep_t["Next recession start"] = ep_t["Next recession start"].fillna("none")
    ep_t["Lead (months)"] = ep_t["Lead (months)"].map(lambda v: "n/a" if v != v else f"{int(v)}")
    ep_t["Min spread (pp)"] = ep_t["Min spread (pp)"].map(lambda v: f"{v:+.2f}")

    fetched = D["fetched_at"]
    data_notes = (
        f"Snapshot fetched {fetched} (America/Los_Angeles). Last observations: T10Y3M/T10Y2Y {as_of}, USREC {D['usrec_last_month'][:7]}, "
        f"UNRATE {D['unrate_last_month'][:7]}, excess bond premium {D['ebp_last_month'][:7]}."
    )

    tbl_all = _md_table(_score_table(win, "1990-2025", boot))
    tbl_pre = _md_table(_score_table(win, "1990-2021"))
    tbl_pre18 = _md_table(_score_table(win, "1990-2018"))
    tbl_cur = _md_table(cur_t)
    tbl_rob = _md_table(sens_t)
    tbl_coef = _md_table(coef_p, {"Coefficient": ".3f", "HAC s.e.": ".3f", "z": ".2f", "p-value": ".3f"})
    tbl_ep = _md_table(ep_t)

    method = f"""**Target.** `y(t) = 1` if the NBER recession indicator (FRED `USREC`) equals 1 in *any* of months t+1 ... t+12, evaluated only for origin months t that are not already in a recession. This is "will a recession start within a year", the practitioner version of the NY Fed model. The NY Fed's own target is a recession *exactly* at t+12; that variant is reported under robustness.

**Predictors (all at the origin month).** 10-year minus 3-month spread (`T10Y3M`, monthly mean of daily values; spliced with `GS10 - TB3MS` before FRED's 1982 start), 10-year minus 2-year spread (`T10Y2Y`, from 1976), Moody's Baa minus 10-year Treasury (`BAA10Y`, spliced with `BAA - GS10` before 1986), the Sahm-rule gap (3-month average unemployment minus its minimum over the previous 12 months, computed from `UNRATE`), and the Gilchrist-Zakrajsek excess bond premium (Federal Reserve Board). Unemployment and EBP are published after month-end, so they enter with a **one-month lag**.

**Models.** (1) Probit on the 10y-3m spread alone, the NY Fed specification. (2) Probit on the 10y-2y spread. (3) Probit and (4) logit on the four predictors. (5) Random forest and (6) gradient boosting on the same four predictors. A climatology benchmark (training-sample base rate) is the reference for Brier skill. Hyper-parameters are fixed in `src/config.py` before any out-of-sample scoring and are not tuned.

**Strictly out-of-sample, expanding window.** For each month t from January 1990, every model is re-estimated using only rows s with s + 12 <= t, i.e. rows whose 12-month label had already been fully observed by t (an embargo equal to the horizon, so no training label overlaps the forecast month). The estimated model scores month t. A unit test scrambles all data after t and checks that the forecast at t does not change. Models are compared on exactly the same {n_oos} months. Origins in the last 12 months have no label yet and are not scored.

**Metrics.** AUC (ranking), Brier score (probability accuracy; lower is better), Brier skill vs the climatology forecast, log loss, and a calibration chart with five equal-count bins plus a logistic recalibration slope. Because the label looks 12 months ahead, consecutive months are strongly dependent and there are only four recessions out of sample, so confidence intervals come from a **moving-block bootstrap** (24-month blocks, {C.BOOT_REPS:,} resamples), and in-sample probit standard errors are Newey-West (HAC, 12 lags)."""

    limits = f"""- **Four out-of-sample recessions.** 1990, 2001, 2008 and 2020 (the last caused by an exogenous shock). Every number here has wide uncertainty; the bootstrap intervals show it.
- **Not real-time data.** FRED series are today's vintages. Unemployment is lightly revised, and the NBER dates recessions months after the fact; the embargo and the 24-month variant partly address, but do not remove, that. Recession status of the origin month (used to filter the sample) is also known only with a lag in real time.
- **Spliced history.** Before 1982 the 10y-3m spread uses `GS10 - TB3MS`; over the {int(D['splice_10y3m_overlap_n'])}-month overlap it differs from `T10Y3M` by {D['splice_10y3m_overlap_mean_abs_diff_pp']:.2f} pp on average (correlation {D['splice_10y3m_overlap_corr']:.3f}). The pre-1986 credit spread uses `BAA - GS10` (mean absolute gap {D['splice_credit_overlap_mean_abs_diff_pp']:.3f} pp).
- **Sahm rule reproduced, not downloaded.** My calculation differs from FRED's real-time `SAHMREALTIME` by at most {D['sahm_vs_fred_max_abs_diff_pp']:.2f} pp ({D['sahm_vs_fred_mean_abs_diff_pp']:.3f} on average; later unemployment revisions). The BLS never published October 2025 unemployment; I average the available months in that window.
- **Overlapping labels.** Pseudo-R2 and t-statistics from overlapping 12-month labels are not independent evidence; HAC errors are reported for the probit.
- **No trading claim.** This forecasts recession risk, not asset returns.
- Educational research; not investment advice."""

    layout = """```
yield-curve-recession-forecast/
├── run_pipeline.py        # one command: data -> panel -> backtest -> tables -> charts -> report
├── requirements.txt
├── src/
│   ├── config.py          # series IDs, horizon, evaluation window, fixed model hyper-parameters
│   ├── data.py            # FRED / Fed download + provenance manifest (SHA-256, fetch time)
│   ├── features.py        # monthly panel, splices, Sahm rule, 12-month labels, publication lags
│   ├── models.py          # probit / logit / random forest / gradient boosting behind one interface
│   ├── backtest.py        # expanding-window, embargoed out-of-sample engine
│   ├── metrics.py         # AUC, Brier, calibration, block bootstrap
│   ├── analysis.py        # inversion history, 2022-24 episode, current forecast, robustness
│   ├── plots.py           # all charts
│   └── report.py          # writes README.md and report/research_note.* from results/
├── tests/                 # label logic, Sahm rule, splice, leakage, metrics
├── data/raw/              # cached FRED/Fed CSVs + manifest.json
├── results/               # CSV/JSON outputs (predictions, scores, calibration, robustness, current)
├── figures/               # 8 PNG charts
└── report/                # research_note.md and research_note.pdf
```"""

    figs = """![Spread and out-of-sample probability](figures/01_spread_and_probability.png)

![Out-of-sample probabilities by model](figures/02_model_probabilities.png)

![Calibration](figures/04_calibration.png)

![ROC curves](figures/03_roc.png)

![Scores with block-bootstrap intervals](figures/05_scores.png)

![The 2022-24 inversion](figures/06_inversion_2022_2024.png)

![Inversion history](figures/07_inversion_episodes.png)

![Current probability](figures/08_current_probability.png)"""

    # ---------------- README
    readme = f"""# Can the yield curve forecast US recessions?
### A probit / logit / machine-learning comparison with strictly out-of-sample evaluation, 1990-2025
**Tanner Lyon, UC Berkeley**

## Headline
{headline}

{findings}

![Hero chart](figures/01_spread_and_probability.png)

## Research question
Does the slope of the Treasury yield curve forecast whether the US economy enters a recession within 12 months, and does adding credit, labour-market and bond-premium information (or a non-linear machine-learning model) improve on the NY Fed's one-variable probit? What does the 2022-24 inversion, which has not been followed by an NBER recession as of the data date, imply for how much to trust the signal?

## Method
{method}

## Results
**Out-of-sample scores, all scored origins ({S['oos_first_origin'][:7]} to {S['oos_last_labelled_origin'][:7]}).** AUC and Brier intervals are 95% moving-block-bootstrap intervals.

{tbl_all}

**Before the 2022-24 inversion (origins through December 2021).** The same models, same expanding-window procedure, restricted to months before the inversion could be scored:

{tbl_pre}

The benchmark has no AUC (a base rate carries no ranking information). Brier skill = 1 - Brier / Brier of the climatology forecast; negative means worse than always forecasting the historical base rate. Origins through 2018 (before COVID too), the 2022-2025 origins alone and the full window are in `results/scores_by_window.csv`.

### Calibration
![Calibration](figures/04_calibration.png)

Logistic recalibration slope (1 = perfect, below 1 = overconfident): {", ".join(f"{SHORT[m]} {slopes.loc[m,'cal_slope']:.2f}" for m in slopes.index)}. {cal_sentence}

### Robustness
{tbl_rob}

The long-sample variant trains the spread-only probit on the whole 1953+ history and scores from 1970 (more recessions, same procedure). "NY Fed target" uses the exact original definition (recession at t+12, all months).

### Four-predictor probit, fitted on all labelled data (HAC standard errors)
{tbl_coef}

Training {coef[coef['model']==FULLP]['n'].iloc[0]:.0f} months. In this snapshot the credit-spread and Sahm terms are not individually significant, while the excess bond premium has a *positive* sign as expected; the spread and credit terms are correlated, so individual coefficients should not be over-read.

## The 2022-24 inversion
{e22}

![The 2022-24 inversion](figures/06_inversion_2022_2024.png)

{tbl_ep}

![Inversion history](figures/07_inversion_episodes.png)

## Current probability
![Current probability](figures/08_current_probability.png)

{tbl_cur}

{data_notes}

## How to run
Python 3.13 was used.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_pipeline.py          # cached data snapshot -> identical results (~6 min, mostly the 420-month backtest)
.venv/bin/python run_pipeline.py --reuse  # skip the backtest and rebuild tables/charts from results/oos_predictions.csv
.venv/bin/python run_pipeline.py --fetch  # re-download the latest FRED data first (numbers will change)
.venv/bin/pytest -q
```
No API key is needed. The pipeline downloads `fredgraph.csv?id=...` files from FRED and the excess-bond-premium CSV from the Federal Reserve Board.

## Project layout
{layout}

## Data sources
- FRED series [T10Y3M](https://fred.stlouisfed.org/series/T10Y3M), [T10Y2Y](https://fred.stlouisfed.org/series/T10Y2Y), [BAA10Y](https://fred.stlouisfed.org/series/BAA10Y), [USREC](https://fred.stlouisfed.org/series/USREC) (NBER-based recession indicator), [UNRATE](https://fred.stlouisfed.org/series/UNRATE), plus [GS10](https://fred.stlouisfed.org/series/GS10), [TB3MS](https://fred.stlouisfed.org/series/TB3MS), [BAA](https://fred.stlouisfed.org/series/BAA) for pre-1982/1986 splices and [SAHMREALTIME](https://fred.stlouisfed.org/series/SAHMREALTIME) for a cross-check only.
- Excess bond premium: Federal Reserve Board, [ebp_csv.csv](https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv) (Gilchrist and Zakrajsek, 2012).
- Method references: Estrella and Mishkin (1996), Estrella and Trubin (2006) for the term-spread probit; Sahm (2019) for the Sahm rule.
- Raw files are cached in `data/raw/` with SHA-256 hashes in `manifest.json`. Check the providers' terms before republishing data.

## Limitations
{limits}

The narrative in "The 2022-24 inversion" was written against the snapshot above; the tables and numbers regenerate from the data, but the prose should be re-read after a `--fetch`.
"""
    (C.ROOT / "README.md").write_text(readme)

    # ---------------- research note (shorter, PDF-friendly)
    note = f"""# Yield-curve recession forecast: research note
**Tanner Lyon · UC Berkeley · data as of {as_of}**

## Bottom line
{headline}

{findings}

![Spread and probability](../figures/01_spread_and_probability.png)

## Approach
{method}

## Out-of-sample results
{tbl_all}

Before the 2022-24 inversion (origins through December 2021):

{tbl_pre}

![Scores](../figures/05_scores.png)

![Calibration](../figures/04_calibration.png)

## What the 2022-24 inversion implies
{e22}

![2022-24](../figures/06_inversion_2022_2024.png)

## Current reading
{tbl_cur}

![Current](../figures/08_current_probability.png)

## Robustness and caveats
{tbl_rob}

{limits}

{data_notes}
"""
    C.REPORT_DIR.mkdir(exist_ok=True)
    md = C.REPORT_DIR / "research_note.md"
    md.write_text(note)
    _pdf(md)


CSS = """
@page { size: Letter; margin: 0.6in; }
body { font-family: 'IBM Plex Sans','Noto Sans',sans-serif; font-size: 9.4pt; line-height: 1.4; color:#1f2933; }
h1 { font-size: 19pt; color:#0f2f4f; margin:0 0 2px; } h2 { font-size: 12.5pt; color:#0f2f4f; border-bottom:2px solid #c9a227; padding-bottom:2px; margin:14px 0 6px; page-break-after: avoid; }
img { max-width: 100%; display:block; margin: 6px auto; page-break-inside: avoid; }
table { border-collapse: collapse; width:100%; font-size: 7.6pt; margin: 6px 0; } th { background:#0f2f4f; color:#fff; padding:3px 5px; text-align:left; }
td { border-bottom:1px solid #d9e2ec; padding:2px 5px; } tr:nth-child(even) td { background:#f5f8fb; } tr { page-break-inside: avoid; }
code { background:#eef2f6; padding:0 3px; font-size: 8.4pt; } p { margin: 4px 0; } li { margin: 2px 0; }
"""


def _pdf(md_path):
    import markdown
    body = markdown.markdown(md_path.read_text(), extensions=["tables", "sane_lists"])
    html = md_path.with_suffix(".html")
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    pdf = md_path.with_suffix(".pdf")
    try:
        subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
    except (FileNotFoundError, subprocess.SubprocessError):
        print("PDF skipped: headless Chrome not available (markdown report still written)")
