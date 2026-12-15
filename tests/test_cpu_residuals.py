import numpy as np
from scripts import cpu_residuals as pilot


def test_future_does_not_change_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    y, _ = pilot.generate(length=pilot.END, seed=7, replicates=1, **pilot.SCENARIOS["trend_sine"])
    y = y[:, 0]
    cutoff = pilot.VAL + 96
    for i in range(2):
        list(pilot.study(y, dict(scenario="control", seed=7, rep=i)))
        y[cutoff:] += 50
    with np.load(tmp_path / "control_7_0.npz") as a, np.load(tmp_path / "control_7_1.npz") as b:
        known = a["origins"] <= cutoff
        for key in ("ARIMA", "SeasonalNaive", "direct", "ARIMA_correction", "SeasonalNaive_correction"):
            np.testing.assert_allclose(a[key][known], b[key][known])
        for key in ("ARIMA_errors", "SeasonalNaive_errors"):
            np.testing.assert_allclose(a[key][:cutoff], b[key][:cutoff])
        assert not np.array_equal(a["actual"][known], b["actual"][known])



def test_short_interactive_series_splits_and_metrics():
    from tshybrid.residual_analysis import analyze_series, split_bounds

    y, _ = pilot.generate(length=2400, replicates=1, seed=13, **pilot.SCENARIOS["amp3_sd1"])
    z, rows = analyze_series(y[:, 0])
    train, val = split_bounds(len(y))
    origins = z["origins"]
    assert np.all(origins[origins < train] + 96 <= train)
    assert np.all(origins[origins < val] + 96 <= val)
    test = origins >= val
    assert test.sum() == 5
    for row in rows:
        h, name = row["horizon"], row["base"]
        prediction = z[name] + z[name+"_correction"]
        delta = (prediction - z["actual"])[test, :h]
        np.testing.assert_allclose(row["corrected"], np.mean(delta**2))
