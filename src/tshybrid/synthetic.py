"""Controlled time series. Only the sum is passed to the forecasting models."""
import numpy as np


def _trend(t, rng, kind="linear", rate=0.0, change=0.5, after=0.0):
    """Time is measured in reference cycles. Rates are per cycle."""
    if kind == "linear":
        return rate * t
    if kind == "quadratic":
        return rate * t**2
    if kind == "exponential":
        return np.expm1(rate * t)
    if kind == "piecewise":
        if not 0 < change < 1:
            raise ValueError("change must be a fraction in (0,1)")
        return rate * t + (after - rate) * np.maximum(t - t[int(change * len(t))], 0)
    if kind == "walk":
        return rate * np.sqrt(t[1] - t[0]) * rng.normal(size=t.shape).cumsum(axis=0)
    raise ValueError(f"Unknown trend {kind}")


def _wave(t, rng, period, amplitude, phase=None, end_period=None, end_amplitude=None):
    if period <= 0 or (end_period is not None and end_period <= 0):
        raise ValueError("Periods must be positive")
    if phase is None:
        phase = rng.uniform(0, 2 * np.pi, (1, t.shape[1]))
    angle = 2 * np.pi * t / period
    if end_period is not None:
        periods = np.linspace(period, end_period, len(t))
        angle = 2 * np.pi * np.r_[0., np.cumsum(1 / periods[:-1])][:, None]
    if end_amplitude is not None:
        amplitude = np.linspace(amplitude, end_amplitude, len(t))[:, None]
    return amplitude * np.sin(angle + phase)


def _structure(t, rng, kind="ar1", rho=0.8, sd=1., phi2=0., theta=0.,
               after=-0.5, change=0.5, period=24):
    """sd is the marginal AR(1) scale, or innovation scale for AR(2)/ARMA/nonlinear."""
    if sd < 0:
        raise ValueError("sd must be nonnegative")
    if kind == "hidden_season":
        return _wave(t, rng, period, sd * np.sqrt(2))
    if kind not in {"ar1", "ar2", "arma", "nonlinear", "regime"}:
        raise ValueError(f"Unknown structure {kind}")
    if kind == "ar2":
        if max(abs(np.roots([1, -rho, -phi2]))) >= 1:
            raise ValueError("Unstable AR(2)")
    elif abs(rho) >= 1 or (kind == "regime" and (abs(after) >= 1 or not 0 < change < 1)):
        raise ValueError("Invalid AR coefficient or regime change")
    # Start AR(1) in its stationary distribution. Warm up more general processes.
    start = 0 if kind in {"ar1", "regime"} else 512
    z = rng.normal(size=(len(t) + start, t.shape[1])) * sd
    x = z.copy()
    for i in range(1, len(z)):
        if kind in {"ar1", "regime"}:
            a = after if kind == "regime" and i >= int(change * len(t)) else rho
            x[i] = a * x[i-1] + np.sqrt(1 - a*a) * z[i]
        elif kind == "nonlinear":
            x[i] += rho * np.tanh(x[i-1])
        else:
            x[i] += rho * x[i-1]
            if kind == "ar2" and i >= 2:
                x[i] += phi2 * x[i-2]
            if kind == "arma":
                x[i] += theta * z[i-1]
    return x[start:]


def _noise(signal, rng, sd=None, df=None, end_scale=1., snr_db=None, reference_steps=None):
    if end_scale < 0 or (sd is not None and sd < 0):
        raise ValueError("Negative noise scale")
    if df is None:
        z = rng.normal(size=signal.shape)
    else:
        if df <= 2:
            raise ValueError("Student noise needs df > 2 for finite variance")
        z = rng.standard_t(df, size=signal.shape) * np.sqrt((df-2)/df)
    envelope = np.linspace(1., end_scale, len(z))[:, None]
    if snr_db is not None:
        if sd is not None or reference_steps is None or not 2 <= reference_steps <= len(z):
            raise ValueError("snr_db requires reference_steps and no sd")
        scale = signal[:reference_steps].std(axis=0)
        if np.any(scale == 0):
            raise ValueError("SNR undefined for constant signals")
        sd = scale * 10**(-snr_db/20) / np.sqrt(np.mean(envelope[:reference_steps]**2))
    return z * envelope * (1. if sd is None else sd)


def generate(*, length, replicates, seed, cycle=96, trend=None, seasons=(), structure=None,
             noise=None, outlier_probability=0., outlier_size=0., shifts=(), multiplicative=False):
    """Return [time, replicate] observations and separate additive contributions.

    Streams have permanent IDs so changing a trend or adding a second season
    leaves the noise, first phase and AR innovations paired across scenarios.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("A nonnegative integer seed is required")
    if length < 2 or replicates < 1 or cycle <= 0 or not 0 <= outlier_probability <= 1 or outlier_size < 0:
        raise ValueError("Invalid dimensions, cycle or outlier probability")

    def stream(index):
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index,)))

    t = np.broadcast_to(np.arange(length, dtype=float)[:, None], (length, replicates))
    level = _trend(t / cycle, stream(0), **(trend or {}))
    seasonal = sum((_wave(t, stream(10+i), **wave) for i, wave in enumerate(seasons)), np.zeros_like(t))
    if multiplicative:
        seasonal *= 1 + level
    residual = _structure(t, stream(1), **structure) if structure is not None else np.zeros_like(t)
    shift = np.zeros_like(t)
    for step, size in shifts:
        if not isinstance(step, int) or not 0 <= step < length:
            raise ValueError("Shift step outside series")
        shift[step:] += size
    signal = level + seasonal + residual + shift
    error = _noise(signal, stream(2), **noise) if noise is not None else np.zeros_like(t)
    spikes = (stream(3).random(t.shape) < outlier_probability) * stream(4).choice([-1., 1.], t.shape) * outlier_size
    parts = dict(trend=level, seasonal=seasonal, structure=residual, shift=shift, noise=error, outliers=spikes)
    observed = signal + error + spikes
    if not np.isfinite(observed).all():
        raise ValueError("Nonfinite synthetic values")
    return observed, parts
