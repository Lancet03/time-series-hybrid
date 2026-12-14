"""Repeat the last observed cycle, optionally model its lag differences."""
import numpy as np

from .base import Forecast, Model


class SeasonalNaive(Model):
    def __init__(self, period):
        if not isinstance(period, int) or period < 1:
            raise ValueError("Seasonal period must be a positive integer")
        self.period = period
        self.metadata = {"period": period, "point_forecast": "repeat last observed cycle"}

    def predict(self, x, horizon):
        if x.shape[-1] < self.period:
            raise ValueError("Seasonal forecast needs at least one full cycle")
        return Forecast(x[..., -self.period:][..., np.arange(horizon) % self.period])

    def components(self, x, horizon, warmup):
        if warmup != self.period or x.shape[-1] <= warmup:
            raise ValueError("Seasonal hybrid requires warmup == period < context")
        if horizon > self.period:
            raise ValueError("Additive lag differences require horizon <= period")
        return self.predict(x, horizon), x[..., warmup:] - x[..., :-warmup]
