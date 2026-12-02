"""Exp-05 cutoff, outlier, reporting and submission contracts."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from check_submission import validate
from forecast import FOLDS, calendar_model, model
from exp05 import evaluate, export_artifacts
from target_selection import _fold_data


def synthetic():
    dates = pd.date_range('2013-07-01', '2014-09-30')
    t = np.arange(len(dates))
    return pd.DataFrame({
        'total_purchase_amt': 260e6 + 20e6*np.cos(t*2*np.pi/7),
        'total_redeem_amt': 230e6 + 25e6*np.sin(t*2*np.pi/7),
    }, index=dates)


class DecoupledTests(unittest.TestCase):
    def test_every_fold_and_september_ignore_unseen_labels(self):
        data = synthetic()
        for start in [*FOLDS, '2014-09-01']:
            forecast = calendar_model(data, start, 'decoupled')
            tampered = data.copy()
            tampered.loc[start:, :] *= 1000
            np.testing.assert_array_equal(
                forecast, calendar_model(tampered, start, 'decoupled'))
            self.assertEqual(forecast.shape, (30, 2))
            self.assertTrue(np.isfinite(forecast).all())
            self.assertTrue((forecast >= 0).all())

    def test_outlier_does_not_explode_level(self):
        data = synthetic()
        normal = model(data, '2014-09-01', 'decoupled')
        tampered = data.copy()
        tampered.loc['2014-08-20', 'total_redeem_amt'] *= 100
        after = model(tampered, '2014-09-01', 'decoupled')
        self.assertLess(np.max(after[:, 1] / normal[:, 1]), 1.25)

    def test_acceptance_requires_both_june_and_july_to_improve(self):
        data = synthetic()
        actual = _fold_data(data)
        old = actual * 1.20
        old[:, :5, :] = actual[:, :5, :] * 1.40

        for weak_fold in (1, 2):
            with self.subTest(weak_fold=FOLDS[weak_fold]):
                proposed = actual * 1.05
                proposed[weak_fold] = actual[weak_fold] * 1.28
                with patch('exp05.calendar_model', side_effect=list(proposed)):
                    report, _ = evaluate(data, old)
                self.assertGreater(report['delta_proxy'], 0)
                self.assertLess(report['delta_mape'], 0)
                self.assertEqual(report['nondegrading_folds'], 3)
                self.assertLess(report['new_over30_union'], report['old_over30_union'])
                self.assertLess(report['after']['folds'][weak_fold]['proxy'],
                                report['before']['folds'][weak_fold]['proxy'])
                self.assertFalse(report['accepted'])

        # Positive control: both historically weak folds improve.
        with patch('exp05.calendar_model', side_effect=list(actual * 1.05)):
            report, _ = evaluate(data, old)
        self.assertTrue(report['accepted'])

    def test_holiday_makeup_and_submission_format(self):
        data = synthetic()
        corrected = calendar_model(data, '2014-09-01', 'decoupled')
        raw = model(data, '2014-09-01', 'decoupled')
        self.assertTrue(np.all(corrected[7] <= raw[7]))
        monday = model(data, '2014-09-01', 'decoupled')[28]
        np.testing.assert_allclose(corrected[27], monday)

        old = np.stack([calendar_model(data, s, 'decoupled') for s in FOLDS])
        report, pred = evaluate(data, old)
        self.assertEqual(pred.shape, (4, 30, 2))
        self.assertEqual(len(report['before']['folds']), 4)
        self.assertEqual(len(report['signed_relative_bias']), 4)
        self.assertEqual(len(_fold_data(data)), 4)
        with tempfile.TemporaryDirectory() as tmp:
            result = export_artifacts(
                data, report, pred, corrected,
                f'{tmp}/submission.csv', f'{tmp}/summary.json',
                f'{tmp}/diagnostics.csv',
            )
            validate(f'{tmp}/submission.csv')
            self.assertEqual(len(result), 30)
            self.assertEqual(len(pd.read_csv(f'{tmp}/diagnostics.csv')), 120)


if __name__ == '__main__':
    unittest.main()
