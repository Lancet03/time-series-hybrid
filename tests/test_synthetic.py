import json
from pathlib import Path

import numpy as np
import pytest

from tshybrid.cli import main
from tshybrid.data import load_dataset
from tshybrid.models.base import Forecast
from tshybrid.models.hybrid import Hybrid
from tshybrid.models.seasonal_naive import SeasonalNaive
from tshybrid.runner import read_config, validate_config
from tshybrid.synthetic import generate


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic.yaml"
OPTS = dict(length=1200, replicates=3, seed=3)


def test_paired_factors_and_components():
    setup = dict(**OPTS, seasons=[dict(amplitude=2, period=96)], structure=dict(rho=.7), noise=dict(sd=.5))
    y, parts = generate(**setup)
    changed, second = generate(**setup, trend=dict(rate=.5))
    assert y.shape == (1200, 3)
    np.testing.assert_array_equal(sum(parts.values()), y)
    np.testing.assert_allclose(changed-y, second["trend"], atol=1e-12)
    for name in ("seasonal", "structure", "noise"):
        np.testing.assert_array_equal(parts[name], second[name])
    assert not np.array_equal(y[:, 0], y[:, 1])
    assert not np.array_equal(generate(**{**setup, "seed": 8})[0], y)


@pytest.mark.parametrize("kind", ["linear", "quadratic", "exponential", "piecewise", "walk"])
@pytest.mark.parametrize("process", ["ar1", "ar2", "arma", "hidden_season", "regime", "nonlinear"])
def test_extended_generators(kind, process):
    y, parts = generate(**OPTS, trend=dict(kind=kind, rate=.02),
                        seasons=[dict(period=30, amplitude=1, end_amplitude=2, end_period=40)],
                        structure=dict(kind=process, rho=.5, theta=.3, phi2=.2),
                        noise=dict(df=4, end_scale=2), shifts=[[350, 4]],
                        outlier_probability=.1, outlier_size=15, multiplicative=True)
    np.testing.assert_array_equal(sum(parts.values()), y)
    assert np.all(np.isfinite(y))
    assert np.all(parts["shift"][:350] == 0) and np.all(parts["shift"][350:] == 4)
    assert np.abs(parts["outliers"]).max() == 15


def test_ar1_fixed_marginal_variance_and_correlation():
    for rho in [0., .9, .99]:
        x, _ = generate(length=5000, replicates=64, seed=42, structure=dict(rho=rho, sd=2))
        assert np.std(x) == pytest.approx(2, abs=.08)
        assert np.corrcoef(x[:-1].ravel(), x[1:].ravel())[0, 1] == pytest.approx(rho, abs=.01)


def test_snr_reference_and_no_lookahead(tmp_path):
    setup = dict(**OPTS, trend=dict(rate=.5), noise=dict(snr_db=10, reference_steps=720))
    x, p = generate(**setup)
    y, _ = generate(**setup, shifts=[[720, 1000]])
    np.testing.assert_array_equal(y[:720], x[:720])
    assert np.std(p["trend"][:720])**2 / np.var(p["noise"][:720]) == pytest.approx(10, abs=1.)
    with pytest.raises(ValueError, match="within train"):
        load_dataset(dict(synthetic=setup, split=[.5, .25, .25]), tmp_path)


def test_seasonal_forecast_and_correction():
    x = np.arange(60.).reshape(2, 3, 10)
    base = SeasonalNaive(4)
    np.testing.assert_array_equal(base.predict(x, 6).point, x[..., [-4, -3, -2, -1, -4, -3]])
    forecast, residuals = base.components(x, 4, 4)
    np.testing.assert_array_equal(residuals, np.full((2, 3, 6), 4.))
    with pytest.raises(ValueError, match="horizon"):
        base.components(x, 5, 4)
    with pytest.raises(ValueError, match="warmup"):
        base.components(x, 4, 3)

    class Zero:
        metadata = {}

        def predict(self, history, horizon):
            np.testing.assert_array_equal(history, residuals)
            return Forecast(np.zeros((*history.shape[:-1], horizon)))

    combined = Hybrid(base, Zero(), warmup=4).predict(x, 4)
    np.testing.assert_array_equal(combined.point, forecast.point)
    repeated = np.tile(x[..., -4:], 3)
    np.testing.assert_array_equal(base.components(repeated, 4, 4)[1], 0.)


def test_config_export_and_replay(tmp_path):
    cfg = read_config(CONFIG)
    validate_config(cfg)
    assert len(cfg["datasets"]) == 10
    folder = tmp_path / "synthetic"
    main(["generate", str(CONFIG), "--output", str(folder)])
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for spec, entry in zip(cfg["datasets"], meta["datasets"], strict=True):
        data = load_dataset(spec, CONFIG.parent)
        with np.load(folder / (spec["name"] + ".npz")) as parts:
            np.testing.assert_array_equal(sum(parts.values()), data.raw)
        original = np.load(entry["resolved_path"])
        np.testing.assert_array_equal(original, data.raw)
        assert data.values.shape == (4800, 8)
        assert (data.train_end, data.val_end) == (2880, 3840)
    cfg["horizons"] = [97]
    with pytest.raises(ValueError, match="period"):
        validate_config(cfg)


@pytest.mark.parametrize("override", [
    {"seed": None}, {"structure": {"rho": 1.}}, {"noise": {"df": 2}},
    {"seasons": [{"period": 0, "amplitude": 3}]}, {"outlier_probability": -1},
    {"structure": {"kind": "ar2", "rho": .9, "phi2": .9}},
])
def test_invalid_parameters(override):
    with pytest.raises(ValueError):
        generate(**{**OPTS, **override})
