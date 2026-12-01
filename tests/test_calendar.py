"""Calendar contract and leak-free postprocessing tests for Exp-02."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from forecast import calendar_model, model, simple
from holiday_calendar import calendar_flags

PARAMS = {'window': 112, 'weekday_shrink': 1.5, 'momentum': 1, 'calendar': .4}


def synthetic_history():
    dates = pd.date_range('2013-07-01', '2014-09-30')
    t = np.arange(len(dates))
    return pd.DataFrame({
        'total_purchase_amt': 210_000_000 + 40_000 * t + 25_000_000 * np.cos(t * 2 * np.pi / 7),
        'total_redeem_amt': 150_000_000 + 30_000 * t + 20_000_000 * np.sin(t * 2 * np.pi / 7),
    }, index=dates)


class HolidayCalendarTests(unittest.TestCase):
    def test_official_dates_and_boundary_flags(self):
        days = pd.to_datetime([
            '2013-09-19', '2013-09-22', '2014-05-01', '2014-05-04',
            '2014-06-02', '2014-09-05', '2014-09-06', '2014-09-08',
            '2014-09-28', '2014-09-29', '2014-09-30',
        ])
        f = calendar_flags(days)
        self.assertTrue(f.loc['2013-09-22', 'is_makeup_workday'])
        self.assertTrue(f.loc['2014-05-04', 'is_makeup_workday'])
        self.assertTrue(f.loc['2014-09-28', 'is_makeup_workday'])
        for day in ['2013-09-19', '2014-05-01', '2014-06-02', '2014-09-08']:
            self.assertTrue(f.loc[day, 'is_short_weekday_holiday'])
        self.assertTrue(f.loc['2014-09-06', 'is_holiday_break'])
        self.assertFalse(f.loc['2014-09-06', 'is_short_weekday_holiday'])
        self.assertTrue(f.loc['2014-09-05', 'is_pre_holiday_2d'])
        self.assertTrue(f.loc['2014-09-29', 'is_pre_holiday_2d'])
        self.assertTrue(f.loc['2014-09-30', 'is_pre_holiday_2d'])

    def test_predictions_never_use_fold_or_september_labels(self):
        data = synthetic_history()
        for start in ('2014-05-01', '2014-06-01', '2014-09-01'):
            before = calendar_model(data, start, 'weekly', **PARAMS)
            changed = data.copy()
            changed.loc[start:, :] *= 6
            after = calendar_model(changed, start, 'weekly', **PARAMS)
            np.testing.assert_allclose(before, after, rtol=0, atol=0)

    def test_july_august_unchanged_and_makeup_weekday_proxy(self):
        data = synthetic_history()
        for start in ('2014-07-01', '2014-08-01'):
            np.testing.assert_array_equal(
                calendar_model(data, start, 'weekly', **PARAMS),
                model(data, start, 'weekly', **PARAMS))
        september = calendar_model(data, '2014-09-01', 'weekly', **PARAMS)
        baseline = model(data, '2014-09-01', 'weekly', **PARAMS)
        # Sep 6-7 are regular weekend days, not weekday holiday corrections.
        np.testing.assert_array_equal(september[5:7], baseline[5:7])
        # Sep 8 is a short holiday on Monday; the estimator is capped at 1.0.
        self.assertTrue((september[7] <= baseline[7]).all())
        # Sep 28 is a Sunday that is worked: use Monday's profile.
        hist = data.loc[:'2014-08-31']
        np.testing.assert_allclose(
            september[27],
            simple(hist, pd.DatetimeIndex(['2014-09-29']), **PARAMS)[0])


if __name__ == '__main__':
    unittest.main()
