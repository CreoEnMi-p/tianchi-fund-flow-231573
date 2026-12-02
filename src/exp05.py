"""Exp-05 walk-forward evaluation and reproducible reports."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import COLS, FOLDS, calendar_model
from target_selection import _fold_data, _summarize


def evaluate(daily, exp03_cv_pred):
    """Compare a fixed new forecaster with the frozen Exp-03 on identical folds."""
    actual = _fold_data(daily)
    proposed = np.stack([
        calendar_model(daily, start, 'decoupled') for start in FOLDS
    ])
    old = _summarize(actual, exp03_cv_pred)
    new = _summarize(actual, proposed)
    old_bad = np.abs(exp03_cv_pred - actual) / np.maximum(actual, 1) > .30
    new_bad = np.abs(proposed - actual) / np.maximum(actual, 1) > .30
    old_union = int(old_bad.any(axis=2).sum())
    new_union = int(new_bad.any(axis=2).sum())
    nondegrading = sum(
        after['proxy'] >= before['proxy'] - 1e-9
        for before, after in zip(old['folds'], new['folds'])
    )
    signed = (proposed - actual) / np.maximum(actual, 1)
    old_signed = (exp03_cv_pred - actual) / np.maximum(actual, 1)
    signed_bias = [
        {
            'fold': start,
            'purchase': float(signed[i, :, 0].mean()),
            'redeem': float(signed[i, :, 1].mean()),
            'previous_purchase': float(old_signed[i, :, 0].mean()),
            'previous_redeem': float(old_signed[i, :, 1].mean()),
        }
        for i, start in enumerate(FOLDS)
    ]
    # June and July are the historically weak folds: both must improve,
    # including when running with a local official dataset rather than CI's mirror.
    accepted = (new['cv_proxy'] > old['cv_proxy']
                and new['cv_mape'] < old['cv_mape']
                and nondegrading >= 3 and new_union < old_union
                and new['folds'][1]['proxy'] > old['folds'][1]['proxy']
                and new['folds'][2]['proxy'] > old['folds'][2]['proxy'])
    report = {
        'model': 'robust-independent-level-weekday-shape',
        'parameters': {
            'shape_window': 112, 'weekday_shrink': 1.5,
            'level_window': 28, 'level_winsor_quantiles': [.10, .90],
            'pulse_ratio_threshold': 1.45, 'pulse_level_window': 56,
            'recent_trend_power': .5, 'recent_trend_clip': [.85, 1.15],
            'coarse_month_edge_power': .4,
        },
        'validation_folds': FOLDS,
        'fold_weights': [.15, .20, .30, .35],
        'target_weights': [.45, .55],
        'before': old,
        'after': new,
        'delta_proxy': new['cv_proxy'] - old['cv_proxy'],
        'delta_mape': new['cv_mape'] - old['cv_mape'],
        'old_over30_union': old_union,
        'new_over30_union': new_union,
        'new_over30_targets': int((new_bad & ~old_bad).sum()),
        'resolved_over30_targets': int((old_bad & ~new_bad).sum()),
        'nondegrading_folds': nondegrading,
        'signed_relative_bias': signed_bias,
        'accepted': bool(accepted),
        'data_cutoff': '2014-08-31',
        'note': 'Four folds were used to develop the method: not an untouched holdout; CV proxy is not the official score.',
    }
    return report, proposed


def export_artifacts(daily, report, cv_pred, sep_pred, submission_path,
                     summary_path, diagnostics_path):
    """Write candidate prediction (also if not accepted) and audit diagnostics."""
    days = pd.date_range('2014-09-01', periods=30)
    submission = pd.DataFrame({
        'report_date': days.strftime('%Y%m%d'),
        'purchase': np.rint(sep_pred[:, 0]).astype('int64'),
        'redeem': np.rint(sep_pred[:, 1]).astype('int64'),
    })
    actual = _fold_data(daily)
    signed = (cv_pred - actual) / np.maximum(actual, 1)
    rows = []
    for i, start in enumerate(FOLDS):
        for j, day in enumerate(pd.date_range(start, periods=30)):
            rows.append({
                'fold': start, 'report_date': day.strftime('%Y%m%d'),
                'purchase_signed_relative_error': float(signed[i, j, 0]),
                'redeem_signed_relative_error': float(signed[i, j, 1]),
                'purchase_relative_error': float(abs(signed[i, j, 0])),
                'redeem_relative_error': float(abs(signed[i, j, 1])),
                'purchase_over30': bool(abs(signed[i, j, 0]) > .30),
                'redeem_over30': bool(abs(signed[i, j, 1]) > .30),
            })
    for path in (submission_path, summary_path, diagnostics_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_path, index=False, header=False)
    with open(summary_path, 'w', encoding='utf-8') as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    pd.DataFrame(rows).to_csv(diagnostics_path, index=False)
    return submission
