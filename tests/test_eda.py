"""Exp-04: historical cutoffs, diagnostic algebra, and report generation."""
import json
import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from eda import historical, eta2, cross_month_r2, frozen_momentum, generate
from forecast import FOLDS


def synthetic():
    dates=pd.date_range('2013-07-01','2014-09-30')
    t=np.arange(len(dates))
    return pd.DataFrame({
        'total_purchase_amt': 2e8+120000*t+14e6*np.cos(2*np.pi*t/7),
        'total_redeem_amt': 1.8e8+110000*t+12e6*np.sin(2*np.pi*t/7),
    },index=dates)


class EDATests(unittest.TestCase):
    def test_future_labels_excluded(self):
        data=synthetic()
        first=historical(data)
        data.loc['2014-09-01':]*=1000
        pd.testing.assert_frame_equal(first,historical(data))
        self.assertEqual(first.index.max(),pd.Timestamp('2014-08-31'))

    def test_decomposition_is_numerically_consistent(self):
        y=np.array([0.,2.,0.,2.])
        g=np.array([0,1,0,1])
        m=np.array(['a','a','b','b'])
        self.assertAlmostEqual(eta2(y,g),1.)
        self.assertTrue(np.isfinite(cross_month_r2(y-y.mean(),g,m)))
        e=np.array([-2.,-1.,3.,4.])
        self.assertAlmostEqual(4*e.mean()**2/np.sum(e*e)+np.sum((e-e.mean())**2)/np.sum(e*e),1.)

    def test_momentum_uses_fold_cutoffs(self):
        data=synthetic()
        best={'name':'weekly','params':json.dumps(
            {'window':112,'weekday_shrink':1.5,'momentum':1,'calendar':.4})}
        opt={'name':'frozen-calendar','alternative':-1,'blend_weight':0.}
        selection={'purchase':opt,'redeem':opt}
        first=frozen_momentum(historical(data),best,selection,0.)
        changed=data.copy()
        changed.loc['2014-09-01':]*=8
        second=frozen_momentum(historical(changed),best,selection,0.)
        self.assertEqual(first.shape,(4,30,2))
        np.testing.assert_allclose(first,second,rtol=0,atol=0)

    def test_report_on_synthetic_history(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path=Path(directory)/'daily.csv'
            content=generate(historical(synthetic()),'synthetic history only',daily_output=csv_path)
            diagnostics=pd.read_csv(csv_path,dtype={'report_date':str})
            self.assertEqual(len(diagnostics),120)
            self.assertEqual(diagnostics.report_date.iloc[0],'20140501')
            self.assertEqual(diagnostics.report_date.iloc[-1],'20140830')
            self.assertTrue((diagnostics.report_date<'20140901').all())
            self.assertAlmostEqual(diagnostics.loc[diagnostics.fold=='2014-05-01','purchase_structural_error_cents'].mean(),0.,delta=1.)
        self.assertIn('Exp-04',content)
        for item in ('2014-05','2014-06','2014-07','2014-08','momentum','weekday','day-of-month'):
            self.assertIn(item,content)
        self.assertNotIn('20140901,',content)


if __name__=='__main__':
    unittest.main()
