"""Central configuration: data sources, sample definitions and model settings.

Nothing in this module touches the network or the disk, so it can be imported anywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
# Excess bond premium (Gilchrist & Zakrajsek 2012; updated by the Federal Reserve Board)
EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"

# FRED series -> description. Daily series are averaged to monthly means (the NY Fed convention).
FRED_SERIES = {
    "T10Y3M": "10-year minus 3-month Treasury constant-maturity spread (daily, 1982-)",
    "T10Y2Y": "10-year minus 2-year Treasury constant-maturity spread (daily, 1976-)",
    "BAA10Y": "Moody's Baa corporate yield minus 10-year Treasury (daily, 1986-)",
    "USREC": "NBER recession indicator, 1 = recession month (monthly)",
    "UNRATE": "Civilian unemployment rate (monthly)",
    # Used only to extend T10Y3M and BAA10Y backwards before their FRED start dates
    "GS10": "10-year Treasury constant-maturity yield (monthly average)",
    "TB3MS": "3-month Treasury bill secondary-market rate (monthly average)",
    "BAA": "Moody's seasoned Baa corporate bond yield (monthly)",
    # Cross-check only: FRED's own real-time Sahm-rule series
    "SAHMREALTIME": "FRED real-time Sahm rule recession indicator (cross-check only)",
}

# ----- Forecast target ---------------------------------------------------------------
HORIZON = 12  # months ahead

# ----- Expanding-window evaluation ---------------------------------------------------
EVAL_START = "1990-01-01"   # first forecast origin that is scored
MIN_TRAIN_MONTHS = 60       # refuse to fit with less than this many labelled months
EMBARGO_DEFAULT = HORIZON   # a label for origin s is only usable at origin t if s + embargo <= t
EMBARGO_ROBUST = 24         # sensitivity: also assume NBER dating lag (labels visible after 24m)

# ----- Features ----------------------------------------------------------------------
FEATURES_SPREAD = ["spread_10y3m"]
FEATURES_SPREAD2 = ["spread_10y2y"]
FEATURES_FULL = ["spread_10y3m", "credit_spread", "sahm", "ebp"]

# ----- Models (hyper-parameters fixed ex ante; none are tuned on out-of-sample data) --
RANDOM_STATE = 20261208
GBM_PARAMS = dict(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.7,
                  min_samples_leaf=10, random_state=RANDOM_STATE)
RF_PARAMS = dict(n_estimators=300, max_depth=4, min_samples_leaf=10, max_features="sqrt",
                 random_state=RANDOM_STATE, n_jobs=-1)

# ----- Inference ---------------------------------------------------------------------
BOOT_REPS = 2000
BOOT_BLOCK = 24            # moving-block bootstrap block length (months)
CALIB_BINS = 5             # equal-count bins; only ~4 independent recessions out of sample
