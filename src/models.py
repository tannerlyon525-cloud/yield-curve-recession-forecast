"""Model specifications and a uniform fit/predict interface.

Every model maps a feature DataFrame to P(recession in the next 12 months).
Hyper-parameters are fixed ex ante in config.py; none are tuned on out-of-sample data.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

from . import config as C


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str                      # probit | logit | gbm | rf | climatology
    features: tuple[str, ...]
    label: str = "NY Fed-style"
    train_start: str | None = None  # optional earliest training origin (default: all available)


def default_specs() -> list[Spec]:
    full = tuple(C.FEATURES_FULL)
    return [
        Spec("Probit: 10y-3m spread (NY Fed-style)", "probit", tuple(C.FEATURES_SPREAD),
             train_start="1973-02-01"),
        Spec("Probit: 10y-2y spread", "probit", tuple(C.FEATURES_SPREAD2)),
        Spec("Probit: spread + credit + Sahm + EBP", "probit", full, train_start="1973-02-01"),
        Spec("Logit: spread + credit + Sahm + EBP", "logit", full, train_start="1973-02-01"),
        Spec("Random forest: spread + credit + Sahm + EBP", "rf", full, train_start="1973-02-01"),
        Spec("Gradient boosting: spread + credit + Sahm + EBP", "gbm", full, train_start="1973-02-01"),
        Spec("Climatology (training base rate)", "climatology", (), train_start="1973-02-01"),
    ]


PRIMARY = "Probit: 10y-3m spread (NY Fed-style)"


class FittedModel:
    """Thin wrapper holding a fitted estimator and how to score new rows."""

    def __init__(self, spec: Spec, est, base_rate: float):
        self.spec, self.est, self.base_rate = spec, est, base_rate

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        k = self.spec.kind
        if k == "climatology" or self.est is None:
            return np.full(len(X), self.base_rate)
        if k in ("probit", "logit"):
            return np.asarray(self.est.predict(sm.add_constant(X[list(self.spec.features)],
                                                               has_constant="add")))
        return self.est.predict_proba(X[list(self.spec.features)].values)[:, 1]


def fit(spec: Spec, X: pd.DataFrame, y: pd.Series) -> FittedModel:
    """Fit ``spec`` on training data. With no positives (or no negatives) in the training window
    the model degrades to the training base rate rather than failing."""
    base = float(y.mean()) if len(y) else float("nan")
    if spec.kind == "climatology" or y.nunique() < 2:
        return FittedModel(spec, None, base)
    cols = list(spec.features)
    if spec.kind in ("probit", "logit"):
        Xc = sm.add_constant(X[cols], has_constant="add")
        link = sm.Probit if spec.kind == "probit" else sm.Logit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (ConvergenceWarning, PerfectSeparationWarning, RuntimeWarning))
            try:
                est = link(y.values, Xc).fit(disp=0, maxiter=500)
                if not np.isfinite(est.params).all() or np.abs(est.params).max() > 50:
                    raise ValueError("diverged")
            except Exception:  # perfect separation etc.: small ridge penalty keeps it finite
                est = link(y.values, Xc).fit_regularized(alpha=1e-3, disp=0, maxiter=500)
                est = _RegWrapper(est, link, y.values, Xc)
        return FittedModel(spec, est, base)
    if spec.kind == "gbm":
        est = GradientBoostingClassifier(**C.GBM_PARAMS).fit(X[cols].values, y.values)
    elif spec.kind == "rf":
        est = RandomForestClassifier(**C.RF_PARAMS).fit(X[cols].values, y.values)
    else:
        raise ValueError(spec.kind)
    return FittedModel(spec, est, base)


class _RegWrapper:
    """Predict from a penalised statsmodels fit (fit_regularized returns a bare result)."""

    def __init__(self, res, link, y, X):
        self.params = np.asarray(res.params)
        self._cdf = (sm.families.links.Probit().inverse if link is sm.Probit
                     else sm.families.links.Logit().inverse)

    def predict(self, X):
        return self._cdf(np.asarray(X) @ self.params)


def probit_table(X: pd.DataFrame, y: pd.Series, hac_lags: int = C.HORIZON) -> pd.DataFrame:
    """Probit coefficients with Newey-West (HAC) standard errors - the 12-month forward label
    overlaps, so ordinary standard errors would be far too small."""
    res = sm.Probit(y.values, sm.add_constant(X, has_constant="add")).fit(
        disp=0, cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    out = pd.DataFrame({"coef": res.params, "se_hac": res.bse, "z": res.tvalues, "p": res.pvalues})
    out.index = ["const"] + list(X.columns)
    out.attrs["n"], out.attrs["pseudo_r2"] = int(res.nobs), float(res.prsquared)
    return out
