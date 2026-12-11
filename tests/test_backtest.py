"""Leakage and metric tests on synthetic data (constants are test fixtures, not research data)."""
import numpy as np
import pandas as pd

from src import backtest as B, metrics as X
from src.models import Spec


def _panel(n=260, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1970-01-01", periods=n, freq="MS")
    x = rng.normal(size=n).cumsum() * 0.1 + rng.normal(size=n)
    rec = (pd.Series(x, index=idx).shift(-6) < -1.2).astype(float).values  # recession follows low x
    p = pd.DataFrame({"x": x, "in_recession": rec}, index=idx)
    fwd = pd.concat([pd.Series(rec, index=idx).shift(-k) for k in range(1, 13)], axis=1)
    p["y12_any"] = fwd.max(axis=1).where(fwd.notna().all(axis=1))
    p["y12_point"] = pd.Series(rec, index=idx).shift(-12)
    return p


SPEC = Spec("probit x", "probit", ("x",))


def test_training_rows_respect_embargo():
    p = _panel()
    t = p.index[150]
    m = B.training_mask(p, t, SPEC, "y12_any", embargo=12, expansion_only=True)
    assert p.index[m].max() <= t - pd.DateOffset(months=12)
    assert p.loc[m, "y12_any"].notna().all()
    assert (p.loc[m, "in_recession"] == 0).all()
    m24 = B.training_mask(p, t, SPEC, "y12_any", embargo=24, expansion_only=True)
    assert m24.sum() < m.sum()


def test_prediction_unchanged_when_future_data_is_scrambled():
    """The forecast at origin t must not depend on anything dated after t."""
    p = _panel()
    t = p.index[170]
    base = B.run_backtest(p.loc[:t + pd.DateOffset(months=40)], [SPEC],
                          eval_start=str(t.date()), min_train=30)
    p2 = p.copy()
    rng = np.random.default_rng(1)
    future = p2.index > t
    for c in ["x", "in_recession", "y12_any", "y12_point"]:
        p2.loc[future, c] = rng.permutation(p2.loc[future, c].values)
    alt = B.run_backtest(p2.loc[:t + pd.DateOffset(months=40)], [SPEC],
                         eval_start=str(t.date()), min_train=30)
    a = base[base.origin_month == t]["prob"].iloc[0]
    b = alt[alt.origin_month == t]["prob"].iloc[0]
    # Labels of rows within 12 months before t are unusable, so scrambling the future cannot matter
    assert np.isclose(a, b)


def test_backtest_skips_recession_months_and_censored_labels_flagged():
    p = _panel()
    out = B.run_backtest(p, [SPEC], eval_start="1985-01-01", min_train=30)
    rec_months = set(p.index[p.in_recession == 1])
    assert not (set(out.origin_month) & rec_months)
    assert out["y"].isna().sum() > 0               # newest origins have no label yet
    assert B.common_scored(out)["y"].notna().all()


def test_metrics_basic():
    y = np.array([0, 0, 1, 1])
    assert X.auc(y, np.array([.1, .2, .8, .9])) == 1.0
    assert np.isclose(X.brier(y, np.array([0, 0, 1, 1])), 0.0)
    assert np.isclose(X.brier(y, np.full(4, .5)), 0.25)
    cal = X.calibration_table(np.array([0, 0, 0, 1, 1, 1]), np.linspace(.05, .95, 6), bins=3)
    assert len(cal) == 3 and cal["n"].sum() == 6
    assert cal["obs_freq"].iloc[0] == 0 and cal["obs_freq"].iloc[-1] == 1


def test_block_bootstrap_ordering():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.2).astype(float)
    good = np.clip(y * 0.6 + rng.random(300) * 0.4, 0, 1)
    bad = rng.random(300)
    bb = X.block_bootstrap(y, {"good": good, "bad": bad}, reps=200, block=12, seed=1, baseline="bad")
    g = bb.set_index("model").loc["good"]
    assert g.auc_lo > 0.5 and g.auc_lo <= g.auc_hi
