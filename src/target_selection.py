"""Exp-03: bounded, target-specific selection over the frozen calendar-adjusted baseline.

All historical predictions are 30-day forecasts from their respective cutoffs.
No fold/test-period actual is available to a predictor. The four folds are used
ONLY for comparison/selection and never to fit the underlying forecasters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import COLS, FOLDS, backtest, calendar_model, load_daily

FOLD_WEIGHTS = np.array([.15, .20, .30, .35])
TARGET_WEIGHTS = np.array([.45, .55])
# Exactly four fixed alternatives, with conservative baseline shrinkage.
# This is intentionally not a new 69x69 target-specific hyperparameter search.
ALTERNATIVES = (
    ('weekday-84', 'weekly',
     {'window': 84, 'weekday_shrink': 1.5, 'momentum': 1, 'calendar': .4}),
    ('weekday-smooth', 'weekly',
     {'window': 112, 'weekday_shrink': 4, 'momentum': 1, 'calendar': .4}),
    ('weekday-slow', 'weekly',
     {'window': 112, 'weekday_shrink': 1.5, 'momentum': .5, 'calendar': .4}),
    ('ridge-90', 'ridge',
     {'window': 90, 'alpha': 12, 'slope': .5}),
)
BLEND_WEIGHTS = (.2, .4)


def _options():
    result = [{'name': 'frozen-calendar', 'alternative': -1, 'blend_weight': 0.}]
    for i, (label, _, _) in enumerate(ALTERNATIVES):
        for w in BLEND_WEIGHTS:
            result.append({'name': label, 'alternative': i, 'blend_weight': w})
    return result


def _fold_data(daily):
    actual = []
    for start in FOLDS:
        future = pd.date_range(start, periods=30)
        if len(daily.loc[daily.index < start]) < 70 or not future.isin(daily.index).all():
            raise ValueError('Expected four complete 30-day historical folds')
        actual.append(daily.loc[future, COLS].to_numpy())
    return np.stack(actual)


def _score(actual, pred):
    relative = np.abs(pred - actual) / np.maximum(actual, 1)
    fold_proxy = np.mean((1 - np.minimum(relative, .30) / .30) * 10, axis=1) * 30
    fold_mape = np.mean(relative, axis=1)
    return {
        'relative': relative, 'over30': relative > .30,
        'fold_proxy': fold_proxy, 'fold_mape': fold_mape,
        'target_cv_proxy': FOLD_WEIGHTS @ fold_proxy,
        'target_cv_mape': FOLD_WEIGHTS @ fold_mape,
        'cv_proxy': float((FOLD_WEIGHTS @ fold_proxy) @ TARGET_WEIGHTS),
        'cv_mape': float((FOLD_WEIGHTS @ fold_mape) @ TARGET_WEIGHTS),
    }


def _summarize(actual, pred):
    score = _score(actual, pred)
    rel, bad = score['relative'], score['over30']
    folds = []
    for i, start in enumerate(FOLDS):
        folds.append({
            'start': start,
            'weight': float(FOLD_WEIGHTS[i]),
            'purchase_proxy': float(score['fold_proxy'][i, 0]),
            'redeem_proxy': float(score['fold_proxy'][i, 1]),
            'proxy': float(score['fold_proxy'][i] @ TARGET_WEIGHTS),
            'purchase_mape': float(score['fold_mape'][i, 0]),
            'redeem_mape': float(score['fold_mape'][i, 1]),
            'max_purchase_relative_error': float(rel[i, :, 0].max()),
            'max_redeem_relative_error': float(rel[i, :, 1].max()),
            'max_daily_relative_error': float(rel[i].max()),
            'purchase_over30_days': int(bad[i, :, 0].sum()),
            'redeem_over30_days': int(bad[i, :, 1].sum()),
            'either_over30_days': int(bad[i].any(axis=1).sum()),
        })
    return {
        'cv_proxy': score['cv_proxy'], 'cv_mape': score['cv_mape'],
        'purchase_cv_proxy': float(score['target_cv_proxy'][0]),
        'redeem_cv_proxy': float(score['target_cv_proxy'][1]),
        'purchase_cv_mape': float(score['target_cv_mape'][0]),
        'redeem_cv_mape': float(score['target_cv_mape'][1]),
        'max_purchase_relative_error': float(rel[:, :, 0].max()),
        'max_redeem_relative_error': float(rel[:, :, 1].max()),
        'max_daily_relative_error': float(rel.max()),
        'folds': folds,
    }


def choose(daily, best=None):
    """Select a *pair* of shrunken target models with hard four-fold guards.

    Guarded target-wise: a newly >30%-wrong date/target is not allowed.
    Combined fold score must not fall in at least 3/4 folds.
    If no genuinely improving pair is found, retain frozen calendar baseline.
    """
    if best is None:
        results = backtest(daily)
        if results.empty:
            raise RuntimeError('No valid baseline model')
        best = results.iloc[0]
    base_name, base_args = best['name'], json.loads(best['params'])
    actual = _fold_data(daily)

    def folds_for(name, args):
        return np.stack([calendar_model(daily, start, name, **args) for start in FOLDS])

    base = folds_for(base_name, base_args)
    others = [folds_for(name, args) for _, name, args in ALTERNATIVES]
    opts = _options()
    choices = []
    base_score = _score(actual, base)

    for target in range(2):
        single = []
        original_bad = base_score['over30'][:, :, target]
        for option in opts:
            idx, weight = option['alternative'], option['blend_weight']
            pred = base[:, :, target] if idx == -1 else (
                (1 - weight) * base[:, :, target] + weight * others[idx][:, :, target])
            rel = np.abs(pred - actual[:, :, target]) / np.maximum(actual[:, :, target], 1)
            new_bad = (rel > .30) & ~original_bad
            if new_bad.any():
                continue
            fold_proxy = np.mean((1 - np.minimum(rel, .30) / .30) * 10, axis=1) * 30
            single.append((option, pred, fold_proxy))
        choices.append(single)

    winner = None
    best_utility = 0.
    # At most (1 + 4*2)^2 = 81 fixed combinations before the zero-day filter.
    for opt_p, pred_p, fold_p in choices[0]:
        for opt_r, pred_r, fold_r in choices[1]:
            combined_fold = .45 * fold_p + .55 * fold_r
            old_fold = base_score['fold_proxy'] @ TARGET_WEIGHTS
            if np.count_nonzero(combined_fold >= old_fold - 1e-9) < 3:
                continue
            gain = float(FOLD_WEIGHTS @ (combined_fold - old_fold))
            if gain <= 1e-9:
                continue
            # Prefer small changes over potentially overfit high-amplitude blends.
            penalty = .15 * (opt_p['blend_weight'] + opt_r['blend_weight'])
            utility = gain - penalty
            if utility > best_utility + 1e-10:
                best_utility = utility
                winner = (opt_p, opt_r)

    accepted = winner is not None
    if not accepted:
        winner = (opts[0], opts[0])
    pred = _combine(base, others, winner)
    before, after = _summarize(actual, base), _summarize(actual, pred)
    old_bad = _score(actual, base)['over30']
    new_bad = _score(actual, pred)['over30']
    new_bad_dates = [
        {'date': pd.Timestamp(start).strftime('%Y-%m-%d'),
         'target': COLS[k]}
        for i, fold_start in enumerate(FOLDS)
        for j, start in enumerate(pd.date_range(fold_start, periods=30))
        for k in range(2) if new_bad[i, j, k] and not old_bad[i, j, k]
    ]
    nondegrading = sum(a['proxy'] >= b['proxy'] - 1e-9
                       for a, b in zip(after['folds'], before['folds']))
    report = {
        'data_cutoff': '2014-08-31',
        'selection': {'purchase': winner[0], 'redeem': winner[1]},
        'candidate_alternatives': [label for label, _, _ in ALTERNATIVES],
        'shrinkage': list(BLEND_WEIGHTS),
        'evaluated_pair_upper_bound': len(opts) ** 2,
        'accepted': accepted, 'baseline': before, 'independent': after,
        'cv_proxy_delta': after['cv_proxy'] - before['cv_proxy'],
        'nondegrading_folds': nondegrading,
        'new_over30_date_targets': new_bad_dates,
        'data_source': 'supplied local file or public mirror (set by CLI)',
        'note': 'Four folds are used for bounded selection, not an untouched test; CV proxy is not official score.',
    }
    return report, best, pred


def _combine(base, others, selection):
    result = np.array(base, copy=True)
    for target, option in enumerate(selection):
        idx, weight = option['alternative'], option['blend_weight']
        if idx >= 0:
            result[..., target] = ((1 - weight) * base[..., target]
                                   + weight * others[idx][..., target])
    return result


def predict_selected(daily, start, best, selection):
    """Forecast any 30-day horizon, strictly using records before start."""
    base = calendar_model(daily, start, best['name'], **json.loads(best['params']))
    out = base.copy()
    for k, option in enumerate(selection):
        idx, weight = option['alternative'], option['blend_weight']
        if idx >= 0:
            _, name, params = ALTERNATIVES[idx]
            alt = calendar_model(daily, start, name, **params)
            out[:, k] = (1 - weight) * base[:, k] + weight * alt[:, k]
    return np.maximum(out, 0)


def export_artifacts(daily, report, pred, sep_pred, output, summary, diagnostics):
    """Persist a reproducible independent-target experiment and its 30-day forecast."""
    future = pd.date_range('2014-09-01', periods=30)
    submission = pd.DataFrame({
        'report_date': future.strftime('%Y%m%d'),
        'purchase': np.rint(sep_pred[:, 0]).astype('int64'),
        'redeem': np.rint(sep_pred[:, 1]).astype('int64'),
    })
    for name in (output, summary, diagnostics):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, header=False, index=False)
    with open(summary, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    actual = _fold_data(daily)
    relative = np.abs(pred - actual) / np.maximum(actual, 1)
    rows = []
    for fold_i, start in enumerate(FOLDS):
        for j, day in enumerate(pd.date_range(start, periods=30)):
            rows.append({
                'fold': start, 'report_date': day.strftime('%Y%m%d'),
                'purchase_relative_error': float(relative[fold_i, j, 0]),
                'redeem_relative_error': float(relative[fold_i, j, 1]),
                'purchase_over30': bool(relative[fold_i, j, 0] > .30),
                'redeem_over30': bool(relative[fold_i, j, 1] > .30),
            })
    pd.DataFrame(rows).to_csv(diagnostics, index=False)
    return submission


def print_exp03(report):
    print('Exp-03 accepted:', report['accepted'])
    print('Exp-03 independent target selections:', report['selection'])
    print('Exp-03 baseline cv_proxy={:.4f} purchase={:.4f} redeem={:.4f}'.format(
        report['baseline']['cv_proxy'], report['baseline']['purchase_cv_proxy'],
        report['baseline']['redeem_cv_proxy']))
    print('Exp-03 proposed cv_proxy={:.4f} purchase={:.4f} redeem={:.4f} delta={:+.4f}'.format(
        report['independent']['cv_proxy'], report['independent']['purchase_cv_proxy'],
        report['independent']['redeem_cv_proxy'], report['cv_proxy_delta']))
    print('Exp-03 MAPE purchase {:.4%}->{:.4%}, redeem {:.4%}->{:.4%}, '
          'combined {:.4%}->{:.4%}'.format(
              report['baseline']['purchase_cv_mape'], report['independent']['purchase_cv_mape'],
              report['baseline']['redeem_cv_mape'], report['independent']['redeem_cv_mape'],
              report['baseline']['cv_mape'], report['independent']['cv_mape']))
    print('Exp-03 global max relative error {:.2%}->{:.2%}'.format(
        report['baseline']['max_daily_relative_error'],
        report['independent']['max_daily_relative_error']))
    print('Exp-03 nondegrading folds:', report['nondegrading_folds'],
          'new >30% date-targets:', len(report['new_over30_date_targets']))
    for old, new in zip(report['baseline']['folds'], report['independent']['folds']):
        print('{} total {:.4f}->{:.4f}, purchase {:.4f}->{:.4f}, redeem {:.4f}->{:.4f}, '
              'MAPE purchase {:.2%}->{:.2%}, redeem {:.2%}->{:.2%}, max daily {:.2%}->{:.2%}, '
              'over30 either {}->{}'.format(
                  old['start'], old['proxy'], new['proxy'],
                  old['purchase_proxy'], new['purchase_proxy'],
                  old['redeem_proxy'], new['redeem_proxy'],
                  old['purchase_mape'], new['purchase_mape'],
                  old['redeem_mape'], new['redeem_mape'],
                  old['max_daily_relative_error'], new['max_daily_relative_error'],
                  old['either_over30_days'], new['either_over30_days']))
    if not report['accepted']:
        print('Exp-03: no candidate clears all guards; submission remains frozen calendar baseline')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None)
    parser.add_argument('--output', default='outputs/exp03_submission.csv')
    parser.add_argument('--summary', default='outputs/exp03_summary.json')
    parser.add_argument('--diagnostics', default='outputs/exp03_diagnostics.csv')
    args = parser.parse_args()
    daily = load_daily(args.data)
    report, best, pred = choose(daily)
    report['data_source'] = 'official/local supplied file' if args.data else 'public aggregated mirror'
    selection = (report['selection']['purchase'], report['selection']['redeem'])
    sep_pred = predict_selected(daily, '2014-09-01', best, selection)
    export_artifacts(daily, report, pred, sep_pred,
                     args.output, args.summary, args.diagnostics)
    print_exp03(report)


if __name__ == '__main__':
    main()
