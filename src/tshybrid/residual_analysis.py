"""Causal CPU residual experiment shared by the batch runner and the notebook."""
import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

from .models.seasonal_naive import SeasonalNaive

PREFIX, H, END = 960, 96, 4800
SCENARIOS = {
    "white": dict(noise=dict(sd=1)),
    **{f"amp{a}_sd{s}": dict(seasons=[dict(period=H, amplitude=a)], noise=dict(sd=s))
       for a, s in [(1, 1), (3, 1), (6, 1), (3, 0.25), (3, 3)]},
    **{f"ar{rho}": dict(structure=dict(rho=rho, sd=1)) for rho in (0.3, 0.7, 0.9)},
    "trend_sine": dict(trend=dict(rate=0.5), seasons=[dict(period=H, amplitude=3)], noise=dict(sd=1)),
}


def bases(y, origins):
    # ARIMA(2,0,0) with constant mean. Only the two latest observations enter the state.
    fit = ARIMA(y[:PREFIX], order=(2, 0, 0)).fit()
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("ARIMA did not converge")
    mean = fit.params[0]
    a, b = fit.arparams
    previous, current = y[origins-2] - mean, y[origins-1] - mean
    pred = np.empty((len(origins), H))
    for h in range(H):
        previous, current = current, a*current + b*previous
        pred[:, h] = mean + current
    errors = fit.extend(y[PREFIX:]).resid
    np.testing.assert_allclose(pred[:, 0], y[origins] - errors[origins-PREFIX], atol=1e-7)
    reference = fit.extend(y[PREFIX:origins[-1]]).forecast(H)
    np.testing.assert_allclose(pred[-1], reference, atol=1e-7)
    yield "ARIMA", pred, np.r_[np.full(PREFIX, np.nan), errors]
    seasonal = SeasonalNaive(H)
    forecast = seasonal.predict(y[origins[:, None] + np.arange(-H, 0)], H)
    yield "SeasonalNaive", forecast.point, np.r_[np.full(H, np.nan), y[H:] - y[:-H]]


def ridge(series, origins, target, train, val):
    # One direct regression per horizon. Every lag is relative to the forecast origin.
    x = series[origins[:, None] - np.array([1, 2, 3, 12, 24, 48, 72, 96, 97, 192])]
    x = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-10)
    offset = target[train].mean(0)
    gram = x[train].T @ x[train]
    rhs = x[train].T @ (target[train] - offset)
    candidates = []
    for alpha in (1, 100, 1000):
        weights = np.linalg.solve(gram + alpha*np.eye(len(gram)), rhs)
        pred = offset + x @ weights
        candidates.append((np.mean((target[val]-pred[val])**2), alpha, pred))
    return min(candidates, key=lambda row: row[0])[1:]


def diagnostics(r):
    if np.ptp(r) < 1e-10:
        return dict(variance=r.var(ddof=1), acf1=np.nan, acf48=np.nan, acf96=np.nan,
                    adf_p=np.nan, kpss_p=np.nan)
    corr = acf(r, nlags=H, fft=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kp = kpss(r, regression="c", nlags="auto")[1]
    return dict(variance=r.var(ddof=1), acf1=corr[1], acf48=corr[48], acf96=corr[96],
                adf_p=adfuller(r, maxlag=24, autolag="AIC")[1], kpss_p=kp)


def split_bounds(length):
    """Keep 60/20/20 splits with whole 96-step validation and test windows."""
    if length < 2400 or length % (5 * H):
        raise ValueError("Length must be a multiple of 480 and at least 2400")
    return 3 * length // 5, 4 * length // 5


def analyze_series(y):
    """Return forecasts and metric rows for a single series, without file I/O."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected one finite time series")
    end = len(y)
    train_end, val_end = split_bounds(end)
    rows = []
    origins = np.r_[np.arange(PREFIX+192, train_end-H+1, 4), np.arange(train_end, end-H+1, H)]
    train, val, test = origins < train_end, (origins >= train_end) & (origins < val_end), origins >= val_end
    actual = y[origins[:, None] + np.arange(H)]
    direct_alpha, direct = ridge(y, origins, actual, train, val)
    arrays = dict(y=y, origins=origins, actual=actual, direct=direct)
    for name, base, errors in bases(y, origins):
        alpha, correction = ridge(errors, origins, actual-base, train, val)
        arrays.update({name: base, name+"_errors": errors, name+"_correction": correction})
        diag = diagnostics(errors[PREFIX:train_end])
        for h in (1, 48, 96):
            row = dict(base=name, horizon=h, alpha=alpha, direct_alpha=direct_alpha, **diag)
            for label, pred in [("baseline", base), ("corrected", base+correction), ("direct", direct)]:
                delta = actual[test, :h] - pred[test, :h]
                row[label] = np.mean(delta**2)
                row[label+"_mae"] = np.mean(abs(delta))
            rows.append(row)
    return arrays, rows
