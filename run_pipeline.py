#!/usr/bin/env python
"""Reproducible end-to-end run: data -> panel -> expanding-window backtest -> tables -> charts -> report.

    python run_pipeline.py                # use the cached raw snapshot in data/raw (exact results)
    python run_pipeline.py --fetch        # refresh FRED/Fed data first (results will change)
    python run_pipeline.py --reuse        # skip the (~5 min) backtest, reuse results/oos_predictions.csv
"""
import argparse
import json
import time

import pandas as pd

from src import analysis as A, backtest as B, config as C, data, features as F, models as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="re-download all series first")
    ap.add_argument("--reuse", action="store_true", help="reuse saved out-of-sample predictions")
    args = ap.parse_args()
    t0 = time.time()
    C.RESULTS_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(exist_ok=True)

    if args.fetch:
        print("Fetching data ...")
        data.fetch_all()
    raw = data.load_raw()
    manifest = data.load_manifest()
    panel, diag = F.build_panel(raw)
    diag["fetched_at"] = manifest["fetched_at"]
    panel.to_csv(C.RESULTS_DIR / "panel.csv")
    print(f"Panel {panel.index.min().date()} -> {panel.index.max().date()} ({len(panel)} months)")

    specs = M.default_specs()
    pred_path = C.RESULTS_DIR / "oos_predictions.csv"
    if args.reuse and pred_path.exists():
        preds = pd.read_csv(pred_path, parse_dates=["origin_month"])
    else:
        print("Expanding-window backtest (this takes a few minutes) ...")
        preds = B.run_backtest(panel, specs, verbose=True)
        preds.to_csv(pred_path, index=False)
    scored = B.common_scored(preds)

    print("Scoring ...")
    windows = A.score_windows(scored); windows.to_csv(C.RESULTS_DIR / "scores_by_window.csv", index=False)
    boot = A.bootstrap_table(scored); boot.to_csv(C.RESULTS_DIR / "bootstrap_ci.csv", index=False)
    cal, slopes = A.calibration_all(scored)
    cal.to_csv(C.RESULTS_DIR / "calibration_bins.csv", index=False)
    slopes.to_csv(C.RESULTS_DIR / "calibration_slopes.csv", index=False)

    print("Robustness ...")
    rob = A.robustness(panel); rob.to_csv(C.RESULTS_DIR / "robustness.csv", index=False)

    print("Current forecast ...")
    cur = A.current_probabilities(panel); cur.to_csv(C.RESULTS_DIR / "current_probabilities.csv", index=False)
    curve = A.probit_curve(panel); curve.to_csv(C.RESULTS_DIR / "probit_curve.csv", index=False)
    coefs = A.current_probit_coefficients(panel)
    rows = []
    for name, t in coefs.items():
        t = t.reset_index().rename(columns={"index": "term"}); t.insert(0, "model", name)
        t["n"], t["pseudo_r2"] = t.attrs.get("n"), t.attrs.get("pseudo_r2")
        rows.append(t)
    pd.concat(rows).to_csv(C.RESULTS_DIR / "probit_coefficients.csv", index=False)
    coef_meta = {n: dict(t.attrs) for n, t in coefs.items()}

    print("Inversion history ...")
    # recession dates come from the full NBER series (the panel starts in 1953)
    usrec = data.load_raw()["USREC"].resample("MS").mean()
    ep = A.inversion_episodes(panel["spread_10y3m"], usrec, panel.index.max())
    ep.to_csv(C.RESULTS_DIR / "inversion_episodes.csv", index=False)
    e22 = A.episode_2022(panel, preds, raw["T10Y3M"])
    latest_daily = raw["T10Y3M"].dropna()
    summary = {"data": diag, "coef_meta": coef_meta, "episode_2022": e22,
               "latest_daily_t10y3m": {"date": str(latest_daily.index.max().date()),
                                        "value": float(latest_daily.iloc[-1])},
               "latest_daily_t10y2y": {"date": str(raw["T10Y2Y"].dropna().index.max().date()),
                                        "value": float(raw["T10Y2Y"].dropna().iloc[-1])},
               "oos_first_origin": str(scored["origin_month"].min().date()),
               "oos_last_labelled_origin": str(scored["origin_month"].max().date()),
               "n_oos_months": int(scored["origin_month"].nunique()),
               "n_oos_positive_months": int(scored.drop_duplicates("origin_month")["y"].sum())}
    (C.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from src import plots, report
    print("Charts ...")
    plots.make_all(panel, preds, scored, cal, boot, cur, curve, ep, raw)
    print("Report ...")
    report.build()
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
