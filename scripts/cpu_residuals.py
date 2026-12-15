"""CPU pilot. Run from repository root with the project Python."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

from tshybrid.models.seasonal_naive import SeasonalNaive
from tshybrid.synthetic import generate

PREFIX, TRAIN, VAL, END = 960, 2880, 3840, 4800
H = 96
OUT = Path("outputs/cpu-residuals")
REPORT = Path("reports/cpu_residuals")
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
    corr = acf(r, nlags=H, fft=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kp = kpss(r, regression="c", nlags="auto")[1]
    return dict(variance=r.var(ddof=1), acf1=corr[1], acf48=corr[48], acf96=corr[96],
                adf_p=adfuller(r, maxlag=24, autolag="AIC")[1], kpss_p=kp)


def study(y, key):
    origins = np.r_[np.arange(PREFIX+192, TRAIN-H+1, 4), np.arange(TRAIN, END-H+1, H)]
    train, val, test = origins < TRAIN, (origins >= TRAIN) & (origins < VAL), origins >= VAL
    actual = y[origins[:, None] + np.arange(H)]
    direct_alpha, direct = ridge(y, origins, actual, train, val)
    arrays = dict(y=y, origins=origins, actual=actual, direct=direct)
    for name, base, errors in bases(y, origins):
        alpha, correction = ridge(errors, origins, actual-base, train, val)
        arrays.update({name: base, name+"_errors": errors, name+"_correction": correction})
        diag = diagnostics(errors[PREFIX:TRAIN])
        for h in (1, 48, 96):
            row = dict(**key, base=name, horizon=h, alpha=alpha, direct_alpha=direct_alpha, **diag)
            for label, pred in [("baseline", base), ("corrected", base+correction), ("direct", direct)]:
                delta = actual[test, :h] - pred[test, :h]
                row[label] = np.mean(delta**2)
                row[label+"_mae"] = np.mean(abs(delta))
            yield row
    np.savez_compressed(OUT / "{scenario}_{seed}_{rep}.npz".format(**key), **arrays)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    for scenario, params in SCENARIOS.items():
        for seed in (42, 137, 2026):
            data, _ = generate(length=END, replicates=4, seed=seed, **params)
            for rep, y in enumerate(data.T):
                rows.extend(study(y, dict(scenario=scenario, seed=seed, rep=rep)))
        print(scenario, flush=True)
    df = pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(REPORT / "replicates.csv", index=False)
    df["win"] = df.corrected < df.baseline
    df["best"] = df.win & (df.corrected < df.direct)
    df["adf_reject"] = df.adf_p < .05
    df["kpss_reject"] = df.kpss_p < .05
    summary = df.groupby(["scenario", "base", "horizon"], sort=False).agg(
        {**{k: "mean" for k in ("baseline", "corrected", "direct", "baseline_mae", "corrected_mae",
                                 "direct_mae", "variance", "acf1", "acf48", "acf96")},
         **{k: "sum" for k in ("win", "best", "adf_reject", "kpss_reject")}})
    summary["gain_pct"] = 100*(1-summary.corrected/summary.baseline)
    summary.to_csv(REPORT / "summary.csv", float_format="%.6g")


if __name__ == "__main__":
    main()
