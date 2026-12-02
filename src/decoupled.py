"""Exp-05: independent robust level and clean weekday shape.

The estimator receives *only* observations before the forecasting cutoff.
All constants are fixed; no fitting to the held-out 30-day labels occurs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from holiday_calendar import calendar_flags


def _clean(history):
    """Remove public holiday breaks and make-up days from estimation only."""
    flags = calendar_flags(history.index)
    return history.loc[~(flags['is_holiday_break'] | flags['is_makeup_workday']).to_numpy()]


def predict_level_shape(history, future):
    """Forecast amounts (cents) by robust level x multiplicative weekday shape.

    Shape: 112-day weighted weekday mean, with 1.5 pseudo-observations of
    global mean; remove known holidays/workday swaps before estimating.
    Level: winsorized 28-day deseasonalized mean (10%/90% quantiles).
    For strong upper-tail pulses (p90/median > 1.45), use the 56-day
    deseasonalized median instead. A bounded half-strength 7-day trend
    and the prior B0 coarse month-edge correction finish the estimate.
    """
    future = pd.DatetimeIndex(future)
    shape = _clean(history.tail(112))
    y = shape.to_numpy(dtype=float).copy()
    # Weekday-specific winsorization prevents a single historical spike from
    # shifting *both* the global mean and the weekday factors by orders of magnitude.
    for weekday in range(7):
        selected = np.asarray(shape.index.dayofweek == weekday)
        lo, hi = np.quantile(y[selected], [.10, .90], axis=0)
        y[selected] = np.clip(y[selected], lo, hi)
    weights = np.exp(np.linspace(-1.4, 0, len(shape)))
    center = np.average(y, axis=0, weights=weights)
    factors = np.empty((7, 2))
    for weekday in range(7):
        take = np.asarray(shape.index.dayofweek == weekday)
        w = weights[take]
        factors[weekday] = (
            (np.sum(y[take] * w[:, None], axis=0) + 1.5 * center)
            / (w.sum() + 1.5) / center
        )
    factors /= factors.mean(axis=0)

    recent = _clean(history.tail(28))
    normalized = recent.to_numpy(dtype=float) / factors[recent.index.dayofweek]
    low, high = np.quantile(normalized, [.10, .90], axis=0)
    level = np.clip(normalized, low, high).mean(axis=0)

    # Identify a concentrated historical spike, not a target-month event.
    raw_recent = history.tail(28).to_numpy(dtype=float)
    upper_tail = (
        np.quantile(raw_recent, .90, axis=0)
        / np.maximum(np.median(raw_recent, axis=0), 1)
    )
    long_history = _clean(history.tail(56))
    long_level = np.median(
        long_history.to_numpy(dtype=float) / factors[long_history.index.dayofweek],
        axis=0,
    )
    level = np.where(upper_tail > 1.45, long_level, level)

    recent_week = _clean(history.tail(7))
    short_level = np.median(
        recent_week.to_numpy(dtype=float) / factors[recent_week.index.dayofweek],
        axis=0,
    )
    level *= np.clip(short_level / np.maximum(level, 1), .85, 1.15) ** .5

    # Only a previously used coarse edge-of-month adjustment; no 31-day factor.
    is_edge = np.asarray((shape.index.day <= 3) | (shape.index.day >= 28))
    shape_normalized = y / factors[shape.index.dayofweek]
    edge_ratio = np.clip(
        shape_normalized[is_edge].mean(axis=0)
        / np.maximum(shape_normalized[~is_edge].mean(axis=0), 1),
        .85, 1.15,
    )
    future_edge = np.asarray((future.day <= 3) | (future.day >= 28))[:, None]
    month_factor = np.where(future_edge, edge_ratio ** .4, edge_ratio ** (-.12))
    return np.maximum(level[None, :] * factors[future.dayofweek] * month_factor, 0)
