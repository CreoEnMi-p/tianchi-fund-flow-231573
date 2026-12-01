"""Published 2013–2014 mainland China holiday and make-up working-day calendar.

Sources (published before the 2014-09 forecasting period):
2013: https://www.xinhuanet.com/politics/2012-12/10/c_113968557.htm
2014: https://news.12371.cn/2013/12/11/ARTI1386760358794980.shtml

Holiday periods include ordinary weekends joined to official breaks; these are
not all statutory weekdays. Pre/post flags are observational only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (name, first day, last day); official holiday/break periods.
HOLIDAY_PERIODS = [
    ("2013-new-year", "2013-01-01", "2013-01-03"),
    ("2013-spring", "2013-02-09", "2013-02-15"),
    ("2013-qingming", "2013-04-04", "2013-04-06"),
    ("2013-labor", "2013-04-29", "2013-05-01"),
    ("2013-dragon", "2013-06-10", "2013-06-12"),
    ("2013-mid-autumn", "2013-09-19", "2013-09-21"),
    ("2013-national", "2013-10-01", "2013-10-07"),
    ("2014-new-year", "2014-01-01", "2014-01-01"),
    ("2014-spring", "2014-01-31", "2014-02-06"),
    ("2014-qingming", "2014-04-05", "2014-04-07"),
    ("2014-labor", "2014-05-01", "2014-05-03"),
    ("2014-dragon", "2014-05-31", "2014-06-02"),
    ("2014-mid-autumn", "2014-09-06", "2014-09-08"),
    ("2014-national", "2014-10-01", "2014-10-07"),
]
MAKEUP_WORKDAYS = frozenset(pd.to_datetime([
    "2013-01-05", "2013-01-06", "2013-02-16", "2013-02-17",
    "2013-04-07", "2013-04-27", "2013-04-28", "2013-06-08",
    "2013-06-09", "2013-09-22", "2013-09-29", "2013-10-12",
    "2014-01-26", "2014-02-08", "2014-05-04",
    "2014-09-28", "2014-10-11",
]))

_BREAKS = {
    day: name
    for name, start, end in HOLIDAY_PERIODS
    for day in pd.date_range(start, end)
}
_SHORT_BREAKS = {
    day
    for day, name in _BREAKS.items()
    if name.rsplit("-", 1)[-1] in ("qingming", "labor", "dragon", "autumn")
}
_PRE = {
    pd.Timestamp(start) - pd.Timedelta(days=lag)
    for _, start, _ in HOLIDAY_PERIODS for lag in (1, 2)
}
_POST = {
    pd.Timestamp(end) + pd.Timedelta(days=lag)
    for _, _, end in HOLIDAY_PERIODS for lag in (1, 2)
}


def calendar_flags(dates):
    """Deterministic flags known before forecast, without target labels."""
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({
        "is_holiday_break": [day in _BREAKS for day in dates],
        "holiday_name": [_BREAKS.get(day, "") for day in dates],
        "is_short_weekday_holiday": [
            day in _SHORT_BREAKS and day.dayofweek < 5 for day in dates
        ],
        "is_makeup_workday": [day in MAKEUP_WORKDAYS for day in dates],
        "is_pre_holiday_2d": [day in _PRE for day in dates],
        "is_post_holiday_2d": [day in _POST for day in dates],
    }, index=dates)


def adjust_for_calendar(history, future, baseline, predict_history):
    """Apply only two supported effects, fitted strictly on pre-cutoff history.

    Short (non-Spring/non-National) weekday holiday: estimate historical
    log(actual / one-step-ahead baseline) on *earlier* holiday weekdays.
    Median and n/(n+1) shrinkage guard against tiny, unusual samples.

    Weekend make-up workday: use the fitted model's weekday projection
    (Sunday -> Monday; Saturday -> Friday), retaining its own history.
    Other dates, notably July/August, are never modified. Pre/post holiday
    flags are exported for audit, not adjusted from insufficient evidence.
    """
    future = pd.DatetimeIndex(future)
    baseline = np.asarray(baseline, dtype=float)
    result = baseline.copy()
    flags = calendar_flags(future)

    holiday_mask = flags["is_short_weekday_holiday"].to_numpy()
    if holiday_mask.any():
        log_residuals = []
        for day in history.index:
            if day not in _SHORT_BREAKS or day.dayofweek >= 5:
                continue
            earlier = history.loc[history.index < day]
            if len(earlier) < 70:
                continue
            reference = predict_history(earlier, pd.DatetimeIndex([day]))[0]
            actual = history.loc[day].to_numpy(dtype=float)
            log_residuals.append(np.log(np.maximum(actual, 1) / np.maximum(reference, 1)))
        if len(log_residuals) >= 2:
            n = len(log_residuals)
            correction = np.exp(np.median(log_residuals, axis=0) * n / (n + 1))
            correction = np.clip(correction, .40, 1.0)
            result[holiday_mask] *= correction[None, :]

    for i, day in enumerate(future):
        if day in MAKEUP_WORKDAYS and day.dayofweek >= 5:
            substitute = day + pd.Timedelta(days=1 if day.dayofweek == 6 else -1)
            result[i] = predict_history(history, pd.DatetimeIndex([substitute]))[0]

    return np.maximum(result, 0)
