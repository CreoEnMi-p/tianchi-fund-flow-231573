"""Exp-03 invariants: bounded selection, target separation, and strict cutoff."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from forecast import FOLDS
from target_selection import ALTERNATIVES, _combine, _options, _score, choose, predict_selected


def data():
    index = pd.date_range('2013-07-01', '2014-09-30')
    i = np.arange(len(index), dtype=float)
    return pd.DataFrame({
        'total_purchase_amt': 220e6 + 35000*i + 25e6*np.cos(i*2*np.pi/7),
        'total_redeem_amt': 190e6 + 30000*i + 20e6*np.sin(i*2*np.pi/7),
    }, index=index)


class TargetSelectionTests(unittest.TestCase):
    def test_bounded_independent_composition(self):
        self.assertEqual(len(ALTERNATIVES), 4)
        self.assertEqual(len(_options()), 9)
        base = np.full((4, 30, 2), 100.)
        others = [np.full((4, 30, 2), 200.) for _ in ALTERNATIVES]
        chosen = (_options()[1], _options()[0])
        combined = _combine(base, others, chosen)
        np.testing.assert_array_equal(combined[:, :, 0], np.full((4, 30), 120.))
        np.testing.assert_array_equal(combined[:, :, 1], np.full((4, 30), 100.))

    def test_four_fold_safety_and_cutoff(self):
        df = data()
        best = {
            'name': 'weekly',
            'params': json.dumps({'window': 112, 'weekday_shrink': 1.5,
                                  'momentum': 1, 'calendar': .4}),
            'cv_proxy': 0,
        }
        report, _, _ = choose(df, best)
        self.assertEqual(len(report['baseline']['folds']), 4)
        self.assertEqual(len(report['independent']['folds']), 4)
        self.assertFalse(report['new_over30_date_targets'])
        self.assertGreaterEqual(report['nondegrading_folds'], 3)
        self.assertGreaterEqual(report['cv_proxy_delta'], -1e-8)
        self.assertEqual(report['evaluated_pair_upper_bound'], 81)
        prediction = predict_selected(
            df, '2014-09-01', best,
            (report['selection']['purchase'], report['selection']['redeem']))
        modified = df.copy()
        modified.loc['2014-09-01':] *= 9
        prediction_with_unseen_labels = predict_selected(
            modified, '2014-09-01', best,
            (report['selection']['purchase'], report['selection']['redeem']))
        np.testing.assert_array_equal(prediction, prediction_with_unseen_labels)
        self.assertEqual(prediction.shape, (30, 2))

    def test_scoring_keeps_fold_weights_and_target_weights(self):
        actual = np.ones((4, 30, 2)) * 100
        pred = actual.copy()
        pred[:, :, 0] = 110
        pred[:, :, 1] = 120
        metrics = _score(actual, pred)
        self.assertAlmostEqual(metrics['target_cv_proxy'][0], 200)
        self.assertAlmostEqual(metrics['target_cv_proxy'][1], 100)
        self.assertAlmostEqual(metrics['cv_proxy'], .45 * 200 + .55 * 100)
        self.assertAlmostEqual(metrics['cv_mape'], .45 * .1 + .55 * .2)
        self.assertEqual(len(FOLDS), 4)


if __name__ == '__main__':
    unittest.main()
