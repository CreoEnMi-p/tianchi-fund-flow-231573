"""Regression checks for diagnostics and strict September output contract."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from check_submission import validate
from forecast import FOLDS, baseline_diagnostics, metrics, model


class DiagnosticsTests(unittest.TestCase):
    def test_diagnostics_matches_original_scoring(self):
        idx = pd.date_range('2013-07-01', '2014-08-31')
        t = np.arange(len(idx))
        daily = pd.DataFrame({
            'total_purchase_amt': 150_000_000 + 100_000 * t + 12_000_000 * np.cos(t * 2 * np.pi / 7),
            'total_redeem_amt': 130_000_000 + 80_000 * t + 10_000_000 * np.sin(t * 2 * np.pi / 7),
        }, index=idx)
        params = {'window': 112, 'weekday_shrink': 1.5, 'momentum': 1, 'calendar': .4}
        proxies, mapes, targets = [], [], []
        for start in FOLDS:
            future = pd.date_range(start, periods=30)
            actual = daily.loc[future].to_numpy()
            predicted = model(daily, start, 'weekly', **params)
            p, m, _ = metrics(actual, predicted)
            proxies.append(p)
            mapes.append(m)
            relative = abs(predicted - actual) / np.maximum(actual, 1)
            targets.append(np.mean((1 - np.minimum(relative, .30) / .30) * 10, axis=0) * 30)
        weights = np.array([.15, .20, .30, .35])
        best = {'name': 'weekly', 'params': json.dumps(params),
                'cv_proxy': round(float(weights @ proxies), 4)}
        summary, rows = baseline_diagnostics(daily, best)
        self.assertEqual(len(rows), 120)
        self.assertAlmostEqual(summary['cv_proxy'], weights @ proxies, places=8)
        self.assertAlmostEqual(summary['cv_mape'], weights @ mapes, places=8)
        self.assertAlmostEqual(summary['purchase_cv_proxy'], weights @ np.array(targets)[:, 0], places=8)
        self.assertAlmostEqual(summary['redeem_cv_proxy'], weights @ np.array(targets)[:, 1], places=8)
        self.assertAlmostEqual(summary['cv_proxy'],
                               .45 * summary['purchase_cv_proxy'] + .55 * summary['redeem_cv_proxy'])
        for fold in summary['folds']:
            selected = rows.loc[rows['fold'] == fold['start']]
            self.assertEqual(len(selected), 30)
            self.assertEqual(int(selected['purchase_over30'].sum()), fold['purchase_over30_days'])
            self.assertEqual(int(selected['redeem_over30'].sum()), fold['redeem_over30_days'])
            self.assertEqual(int((selected['purchase_over30'] | selected['redeem_over30']).sum()),
                             fold['either_over30_days'])


class SubmissionTests(unittest.TestCase):
    def test_csv_accepts_valid_and_rejects_bad_formats(self):
        rows = [[d.strftime('%Y%m%d'), '12', '0'] for d in pd.date_range('2014-09-01', periods=30)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'

            def write(content):
                path.write_text('\n'.join(','.join(row) for row in content) + '\n', encoding='utf-8')

            write(rows)
            validate(path)
            for bad in [rows[:-1], [['report_date', 'purchase', 'redeem']] + rows,
                        [*rows[:5], ['20140906', '-1', '2'], *rows[6:]],
                        [*rows[:5], ['20140906', '1.2', '2'], *rows[6:]],
                        [*rows[:5], ['20140906', '1'], *rows[6:]],
                        [*rows[:5], ['20140907', '1', '2'], *rows[6:]]]:
                with self.subTest(bad=bad[5]):
                    write(bad)
                    with self.assertRaises(ValueError):
                        validate(path)


if __name__ == '__main__':
    unittest.main()
