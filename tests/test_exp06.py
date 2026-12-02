import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exp06 as e


def fixture():
    t = np.arange(len(e.DAYS))
    b = pd.DataFrame({
        e.COLS[0]: 10000 + 10*t + (t % 7)*100,
        e.COLS[1]: 8000 + 7*t + (t % 7)*150,
        "tBalance": 100000 + 200*t,
        "consume_amt": 1000 + t % 17,
        "transfer_amt": 7000 + 7*t + (t % 7)*150 - t % 17,
        "direct_purchase_amt": 9000 + 8*t,
        "share_amt": 1000 + 2*t,
    }, index=e.DAYS)
    y = pd.DataFrame({e.YIELDS[0]: 1.5 + .2*np.sin(t/30),
                      e.YIELDS[1]: 5.5 + .3*np.cos(t/30)}, index=e.DAYS)
    s = pd.DataFrame({e.SHIBOR[0]: 3 + .2*np.cos(t/20),
                      e.SHIBOR[1]: 4 + .2*np.sin(t/20)}, index=e.DAYS)
    s = s.loc[s.index.dayofweek < 5]
    return b, y, s


def toy_baseline(history, start):
    assert history.index.max() < pd.Timestamp(start)
    return np.tile(history[e.COLS].tail(28).mean().to_numpy(), (30, 1))


class OfficialTablesTest(unittest.TestCase):
    def test_exact_audit_and_mismatch(self):
        b, _, _ = fixture()
        mirror = b[e.COLS].copy()
        summary, report = e.audit(b, mirror)
        self.assertEqual(summary["matching_days"], 427)
        self.assertEqual(len(report), 427)
        mirror.iloc[3, 1] += 1
        summary, report = e.audit(b, mirror)
        self.assertEqual(summary["mismatching_days"], 1)
        self.assertEqual(summary["max_absolute_difference_cents"][e.COLS[1]], 1)

    def test_ingestion_ignores_future_values(self):
        b, y, s = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            for name, frame, date_col, loader, cols in [
                ("balance", b, "report_date", e.load_balance, e.AMOUNTS),
                ("mirror", b[e.COLS], "report_date", e.load_mirror, e.COLS),
                ("yield", y, "mfd_date", e.load_rates, e.YIELDS),
                ("shibor", s, "mfd_date", e.load_rates, e.SHIBOR),
            ]:
                path = Path(tmp) / (name + ".csv")
                export = frame[cols].copy()
                export.insert(0, date_col, export.index.strftime("%Y%m%d"))
                future = {c: "not-a-number" for c in cols}
                future[date_col] = "20140901"
                pd.concat([export, pd.DataFrame([future])], ignore_index=True).to_csv(path, index=False)
                if name in ("yield", "shibor"):
                    loaded, info = loader(path, cols)
                    self.assertEqual(info["september_date_rows_only"], 1)
                else:
                    loaded = loader(path)
                pd.testing.assert_frame_equal(loaded, frame[cols], check_freq=False,
                                              check_names=False, check_dtype=False)

    def test_all_fold_predictions_invariant_to_future(self):
        b, y, s = fixture()
        for cutoff in [*e.FOLDS, "2014-09-01"]:
            start = pd.Timestamp(cutoff)
            expected = e.corrected_predictions(b, y, s, start, toy_baseline)
            modified = []
            for frame in (b, y, s):
                changed = frame.astype(float).copy()
                changed.loc[changed.index >= start] = np.nan
                changed.loc[start + pd.Timedelta(days=60)] = np.nan
                modified.append(changed)
            actual = e.corrected_predictions(*modified, start, toy_baseline)
            for arm in expected:
                np.testing.assert_allclose(actual[arm], expected[arm], rtol=0, atol=0)

    def test_fixed_four_fold_summary(self):
        b, y, s = fixture()
        results = e.evaluate(b, y, s, toy_baseline)
        self.assertEqual(set(results), {"baseline", *e.GROUPS})
        for arm in results.values():
            self.assertEqual([f["start"] for f in arm["folds"]], e.FOLDS)
            self.assertAlmostEqual(arm["cv_proxy"], sum(
                w*f["proxy"] for w, f in zip(e.WEIGHTS, arm["folds"])))
            self.assertAlmostEqual(arm["cv_proxy"],
                                   .45*arm["purchase_cv_proxy"] + .55*arm["redeem_cv_proxy"])

    def test_missing_official_data_is_explicit_skip(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                sys, "argv", ["exp06.py", "--data-dir", tmp]), redirect_stdout(StringIO()) as out:
            e.main()
        self.assertIn("SKIPPED", out.getvalue())


if __name__ == "__main__":
    unittest.main()
