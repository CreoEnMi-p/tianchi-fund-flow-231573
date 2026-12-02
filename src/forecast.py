"""Tianchi 231573: leak-free 30-day daily total forecasts and walk-forward validation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from holiday_calendar import adjust_for_calendar, calendar_flags

COLS = ['total_purchase_amt', 'total_redeem_amt']
MIRROR_URL = 'https://raw.githubusercontent.com/zhouben3/yuebao-forecast/master/new/date_label.csv'
FOLDS = ['2014-05-01', '2014-06-01', '2014-07-01', '2014-08-01']


def load_daily(path=None):
    if path:
        df = pd.read_csv(path, dtype={'report_date': str})
        # Either official user-level data or an independently aggregated daily table.
        if 'user_id' in df.columns:
            df = df.groupby('report_date', as_index=False)[COLS].sum()
    else:
        with urlopen(MIRROR_URL, timeout=40) as response:
            df = pd.read_csv(response, dtype={'report_date': str})
    df['date'] = pd.to_datetime(df['report_date'].str.zfill(8), format='%Y%m%d')
    daily = df.groupby('date', sort=True)[COLS].sum().astype(float)
    daily = daily.loc[:'2014-08-31']
    expected = pd.date_range(daily.index.min(), '2014-08-31')
    if not daily.index.equals(expected):
        raise ValueError('Missing/duplicate/extra days in daily totals')
    if not np.isfinite(daily.to_numpy()).all() or (daily.to_numpy() < 0).any():
        raise ValueError('Invalid nonnegative amounts')
    # Publicly corroborated August 31 total for the original Tianchi dataset.
    if list(daily.loc['2014-08-31'].astype(int)) != [275090213, 292943033]:
        raise ValueError('Historical input did not match the known 2014-08-31 totals')
    return daily


def weeks(dates):
    return np.asarray(dates.dayofweek)


def simple(history, future, window=56, weekday_shrink=3, momentum=.0, calendar=.0):
    """Exponentially decayed, shrunken weekday calendar plus conservative level trend."""
    hist = history.tail(window)
    y = hist.to_numpy()
    dow = weeks(hist.index)
    decay = np.exp(np.linspace(-1.4, 0, len(hist)))
    center = np.average(y, axis=0, weights=decay)
    d28 = history.tail(28).mean().to_numpy()
    p28 = history.iloc[-56:-28].mean().to_numpy()
    level = (1 - momentum) * center + momentum * d28
    ratio = np.clip(d28 / np.maximum(p28, 1), .85, 1.15)
    if momentum > .5:
        level *= ratio ** ((momentum - .5) * .55)
    factors = np.empty((7, 2))
    for k in range(7):
        mask = dow == k
        vals = y[mask]
        ww = decay[mask]
        # Smooth each weekday toward the global weighted level.
        factors[k] = (np.sum(vals * ww[:, None], axis=0) + weekday_shrink * center) / (sum(ww) + weekday_shrink) / center
    factors /= np.mean(factors, axis=0)
    monthend = ((hist.index.day <= 3) | (hist.index.day >= 28)).astype(float)
    factors_days = factors[dow]
    normalized = y / np.maximum(factors_days, .01)
    a = np.mean(normalized[monthend > 0], axis=0)
    b = np.mean(normalized[monthend == 0], axis=0)
    cal_ratio = np.clip(a / np.maximum(b, 1), .85, 1.15)
    flags = ((future.day <= 3) | (future.day >= 28)).astype(float)[:, None]
    calendar_adj = np.where(flags > 0, cal_ratio[None, :] ** calendar, cal_ratio[None, :] ** (-calendar * 0.3))
    return np.maximum(level[None, :] * factors[weeks(future)] * calendar_adj, 0)


def xdesign(dates, origin, trend=True):
    t = np.asarray((dates - origin).days, float) / 30
    dow = weeks(dates)
    arr = [np.ones(len(dates))]
    arr.extend([(dow == k).astype(float) for k in range(1, 7)])
    dom = np.asarray(dates.day)
    arr.extend([(dom <= 3).astype(float), (dom >= 28).astype(float), ((dom >= 14) & (dom <= 16)).astype(float)])
    if trend:
        arr.append(t)
    return np.column_stack(arr)


def regression(history, future, window=90, alpha=12, slope=0.3):
    hist = history.tail(window)
    origin = hist.index.max()
    x = xdesign(hist.index, origin)
    xf = xdesign(future, origin)
    w = np.exp(np.linspace(-1.6, 0, len(hist)))
    reg = np.diag([0] + [alpha] * 9 + [2 * alpha])
    out = np.zeros((len(future), 2))
    for k in range(2):
        y = np.log(np.maximum(hist.iloc[:, k].to_numpy(), 1))
        coefs = np.linalg.solve(x.T @ (w[:, None] * x) + reg + 1e-8 * np.eye(x.shape[1]), x.T @ (w * y))
        coefs[-1] *= slope
        out[:, k] = np.exp(xf @ coefs)
    return out


def model(daily, start, name, **args):
    start = pd.Timestamp(start)
    h = daily.loc[daily.index < start]
    future = pd.date_range(start, periods=30)
    if name == 'weekly':
        return simple(h, future, **args)
    if name == 'ridge':
        return regression(h, future, **args)
    if name == 'decoupled':
        from decoupled import predict_level_shape
        return predict_level_shape(h, future)
    if name == 'blend':
        k = args['weight']
        a = simple(h, future, window=args['window'], weekday_shrink=args['shrink'], momentum=args['momentum'], calendar=.4)
        b = regression(h, future, window=args['ridge_window'], alpha=args['alpha'], slope=args['slope'])
        return k * a + (1-k) * b
    raise ValueError(name)


def calendar_model(daily, start, name, **args):
    """Postprocess a frozen baseline model using only pre-cutoff holiday evidence."""
    start = pd.Timestamp(start)
    history = daily.loc[daily.index < start]
    future = pd.date_range(start, periods=30)

    def historical_predict(hist, dates):
        if name == 'decoupled':
            from decoupled import predict_level_shape
            return predict_level_shape(hist, dates)
        if name == 'weekly':
            return simple(hist, dates, **args)
        if name == 'ridge':
            return regression(hist, dates, **args)
        if name == 'blend':
            a = simple(hist, dates, window=args['window'],
                       weekday_shrink=args['shrink'], momentum=args['momentum'], calendar=.4)
            b = regression(hist, dates, window=args['ridge_window'],
                           alpha=args['alpha'], slope=args['slope'])
            return args['weight'] * a + (1 - args['weight']) * b
        raise ValueError(name)

    baseline = model(daily, start, name, **args)
    return adjust_for_calendar(history, future, baseline, historical_predict)


def metrics(y, pred):
    relative = np.abs(pred-y) / np.maximum(y, 1)
    # Exact Tianchi error-to-points function is undisclosed. This is only a monotonic proxy.
    clipped = np.minimum(relative, .30)
    proxy = np.mean((1-clipped/.30) * 10, axis=0) @ np.array([.45, .55]) * 30
    mape = np.mean(relative, axis=0) @ np.array([.45, .55])
    within = np.mean(relative < .30, axis=0) @ np.array([.45, .55])
    return float(proxy), float(mape), float(within)



def baseline_diagnostics(daily, best, predictor=model):
    """Inspect baseline or calendar treatment on the unchanged four folds."""
    weights = np.array([.15, .20, .30, .35])
    params = json.loads(best['params'])
    rows, folds = [], []

    for start, weight in zip(FOLDS, weights):
        future = pd.date_range(start, periods=30)
        actual = daily.loc[future].to_numpy()
        pred = predictor(daily, start, best['name'], **params)
        relative = np.abs(pred - actual) / np.maximum(actual, 1)
        target_proxy = np.mean((1 - np.minimum(relative, .30) / .30) * 10, axis=0) * 30
        target_mape = np.mean(relative, axis=0)
        over = relative > .30  # Requested diagnostics use >30%, not >=30%.
        high_dates = []

        for i, day in enumerate(future):
            date = day.strftime('%Y%m%d')
            rows.append({
                'fold': start, 'report_date': date,
                'purchase_relative_error': float(relative[i, 0]),
                'redeem_relative_error': float(relative[i, 1]),
                'purchase_over30': bool(over[i, 0]),
                'redeem_over30': bool(over[i, 1]),
            })
            if over[i].any():
                high_dates.append({
                    'date': date,
                    'purchase_relative_error': float(relative[i, 0]) if over[i, 0] else None,
                    'redeem_relative_error': float(relative[i, 1]) if over[i, 1] else None,
                })

        folds.append({
            'start': start, 'weight': float(weight),
            'purchase_proxy': float(target_proxy[0]), 'redeem_proxy': float(target_proxy[1]),
            'purchase_mape': float(target_mape[0]), 'redeem_mape': float(target_mape[1]),
            'max_purchase_relative_error': float(relative[:, 0].max()),
            'max_redeem_relative_error': float(relative[:, 1].max()),
            'max_daily_relative_error': float(relative.max()),
            'purchase_over30_days': int(over[:, 0].sum()),
            'redeem_over30_days': int(over[:, 1].sum()),
            'either_over30_days': int(over.any(axis=1).sum()),
            'over30_dates': high_dates,
        })

    def weighted(field):
        return float(weights @ np.array([fold[field] for fold in folds]))

    summary = {
        'selected_model': best['name'], 'params': params,
        'fold_weights': {start: float(w) for start, w in zip(FOLDS, weights)},
        'threshold': .30,
        'cv_proxy': .45 * weighted('purchase_proxy') + .55 * weighted('redeem_proxy'),
        'cv_mape': .45 * weighted('purchase_mape') + .55 * weighted('redeem_mape'),
        'purchase_cv_proxy': weighted('purchase_proxy'),
        'redeem_cv_proxy': weighted('redeem_proxy'),
        'purchase_cv_mape': weighted('purchase_mape'),
        'redeem_cv_mape': weighted('redeem_mape'),
        'max_purchase_relative_error': max(fold['max_purchase_relative_error'] for fold in folds),
        'max_redeem_relative_error': max(fold['max_redeem_relative_error'] for fold in folds),
        'max_daily_relative_error': max(fold['max_daily_relative_error'] for fold in folds),
        'folds': folds,
    }
    # Detect accidental divergence from the selection/validation path.
    if predictor is model and abs(summary['cv_proxy'] - float(best['cv_proxy'])) > .000051:
        raise AssertionError('Diagnostic proxy does not match the original backtest')
    return summary, pd.DataFrame(rows)


def print_diagnostics(summary):
    print('Selected baseline: full 4-fold diagnostics (proxy, NOT official Tianchi score):')
    print('  weighted cv_proxy={:.4f}, cv_mape={:.6f}'.format(summary['cv_proxy'], summary['cv_mape']))
    print('  purchase: cv_proxy={:.4f}, MAPE={:.6f}, max relative error={:.2%}'.format(
        summary['purchase_cv_proxy'], summary['purchase_cv_mape'], summary['max_purchase_relative_error']))
    print('  redeem:   cv_proxy={:.4f}, MAPE={:.6f}, max relative error={:.2%}'.format(
        summary['redeem_cv_proxy'], summary['redeem_cv_mape'], summary['max_redeem_relative_error']))
    print('  max daily relative error (either target)={:.2%}'.format(summary['max_daily_relative_error']))
    for fold in summary['folds']:
        print('  {}: purchase proxy={:.4f}, redeem proxy={:.4f}, purchase MAPE={:.4f}, redeem MAPE={:.4f}; '
              '>30% days purchase={}, redeem={}, either={}; max daily error={:.2%}'.format(
                  fold['start'], fold['purchase_proxy'], fold['redeem_proxy'],
                  fold['purchase_mape'], fold['redeem_mape'], fold['purchase_over30_days'],
                  fold['redeem_over30_days'], fold['either_over30_days'],
                  fold['max_daily_relative_error']))
        for bad in fold['over30_dates']:
            parts = []
            if bad['purchase_relative_error'] is not None:
                parts.append('purchase={:.2%}'.format(bad['purchase_relative_error']))
            if bad['redeem_relative_error'] is not None:
                parts.append('redeem={:.2%}'.format(bad['redeem_relative_error']))
            print('    >30% {}: {}'.format(bad['date'], ', '.join(parts)))

def candidates():
    configs = []
    for window in [42, 56, 84, 112]:
        for sh in [1.5, 4, 8]:
            for mom in [0, .5, 1]:
                configs.append(('weekly', {'window': window, 'weekday_shrink': sh, 'momentum': mom, 'calendar': .4}))
    for window in [60, 90, 120]:
        for alpha in [2, 12, 40]:
            for slope in [0, .5, 1]:
                configs.append(('ridge', {'window': window, 'alpha': alpha, 'slope': slope}))
    for weight in [.25, .5, .75]:
        for window in [56, 84]:
            configs.append(('blend', {'weight': weight, 'window': window, 'shrink': 4, 'momentum': .5, 'ridge_window': 90, 'alpha': 12, 'slope': .5}))
    return configs


def backtest(daily):
    result=[]
    for name, args in candidates():
        folds=[]
        for s in FOLDS:
            future = pd.date_range(s, periods=30)
            if len(daily.loc[daily.index < s]) < 70 or not future.isin(daily.index).all():
                continue
            pred = model(daily, s, name, **args)
            proxy, mape, within = metrics(daily.loc[future].to_numpy(), pred)
            folds.append((proxy, mape, within))
        if len(folds) != 4:
            continue
        a = np.array(folds)
        # Later months better match September's level, but all folds must pass.
        weights=np.array([.15, .20, .30, .35])
        result.append({'name':name, 'params':json.dumps(args,sort_keys=True), 'cv_proxy':round(float(weights@a[:,0]),4),
                       'cv_mape':round(float(weights@a[:,1]),6), 'cv_within30':round(float(weights@a[:,2]),5),
                       **{f'{FOLDS[i]}_proxy': round(float(a[i,0]),2) for i in range(4)}})
    return pd.DataFrame(result).sort_values(['cv_proxy','cv_mape'], ascending=[False,True]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=None, help='Local original CSV or aggregate CSV. Omit to use public aggregate mirror.')
    p.add_argument('--output', default='outputs/submission.csv')
    p.add_argument('--validation', default='outputs/validation.csv')
    p.add_argument('--diagnostics', default='outputs/diagnostics.csv')
    p.add_argument('--summary', default='outputs/diagnostic_summary.json')
    p.add_argument('--baseline-output', default='outputs/baseline_submission.csv')
    p.add_argument('--calendar-diagnostics', default='outputs/calendar_diagnostics.csv')
    p.add_argument('--calendar-summary', default='outputs/calendar_summary.json')
    p.add_argument('--calendar-september', default='outputs/calendar_september.csv')
    p.add_argument('--calendar-output', default='outputs/calendar_submission.csv')
    p.add_argument('--exp03-output', default='outputs/exp03_submission.csv')
    p.add_argument('--exp03-summary', default='outputs/exp03_summary.json')
    p.add_argument('--exp03-diagnostics', default='outputs/exp03_diagnostics.csv')
    p.add_argument('--exp05-output', default='outputs/exp05_submission.csv')
    p.add_argument('--exp05-summary', default='outputs/exp05_summary.json')
    p.add_argument('--exp05-diagnostics', default='outputs/exp05_diagnostics.csv')
    opts = p.parse_args()
    daily=load_daily(opts.data)
    results=backtest(daily)
    if results.empty:
        raise RuntimeError('No valid evaluation folds')
    best=results.iloc[0]
    params = json.loads(best['params'])
    baseline_pred = model(daily, '2014-09-01', best['name'], **params)
    calendar_pred = calendar_model(daily, '2014-09-01', best['name'], **params)
    # Use the latest calendar-adjusted main as the frozen, leak-free comparator.
    # Independent target selection is guarded against any newly >30%-wrong date.
    from target_selection import choose, predict_selected, export_artifacts, print_exp03
    exp03_report, _, exp03_cv_pred = choose(daily, best)
    exp03_report['data_source'] = 'official/local supplied file' if opts.data else 'public aggregated mirror'
    selection = (exp03_report['selection']['purchase'], exp03_report['selection']['redeem'])
    exp03_pred = predict_selected(daily, '2014-09-01', best, selection)
    export_artifacts(daily, exp03_report, exp03_cv_pred, exp03_pred,
                     opts.exp03_output, opts.exp03_summary, opts.exp03_diagnostics)
    # New independent model competes on the *same* four folds; previous
    # selection/diagnostics remain frozen for comparison and hash guards.
    from exp05 import evaluate as evaluate_exp05, export_artifacts as export_exp05
    exp05_report, exp05_cv_pred = evaluate_exp05(daily, exp03_cv_pred)
    exp05_report['data_source'] = 'official/local supplied file' if opts.data else 'public aggregated mirror'
    exp05_pred = calendar_model(daily, '2014-09-01', 'decoupled')
    export_exp05(daily, exp05_report, exp05_cv_pred, exp05_pred,
                 opts.exp05_output, opts.exp05_summary, opts.exp05_diagnostics)
    pred = exp05_pred if exp05_report['accepted'] else exp03_pred
    forecast=pd.DataFrame({'report_date':pd.date_range('2014-09-01', periods=30).strftime('%Y%m%d'),
                           'purchase':np.rint(pred[:,0]).astype('int64'), 'redeem':np.rint(pred[:,1]).astype('int64')})
    assert (forecast[['purchase','redeem']]>=0).all().all() and len(forecast)==30
    assert forecast.report_date.iloc[[0,-1]].to_list()==['20140901','20140930']
    calendar_forecast = forecast.copy()
    calendar_forecast['purchase'] = np.rint(calendar_pred[:, 0]).astype('int64')
    calendar_forecast['redeem'] = np.rint(calendar_pred[:, 1]).astype('int64')
    baseline_forecast = forecast.copy()
    baseline_forecast['purchase'] = np.rint(baseline_pred[:, 0]).astype('int64')
    baseline_forecast['redeem'] = np.rint(baseline_pred[:, 1]).astype('int64')
    for filename in (opts.output, opts.validation, opts.baseline_output,
                     opts.calendar_diagnostics, opts.calendar_summary, opts.calendar_september,
                     opts.calendar_output):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
    # Official sample has *no header*, exactly three comma-separated integer columns.
    forecast.to_csv(opts.output,header=False,index=False)
    baseline_forecast.to_csv(opts.baseline_output,header=False,index=False)
    calendar_forecast.to_csv(opts.calendar_output,header=False,index=False)
    results.to_csv(opts.validation,index=False)
    summary, daily_diagnostics = baseline_diagnostics(daily, best)
    calendar_summary, calendar_rows = baseline_diagnostics(daily, best, predictor=calendar_model)
    summary['data_source'] = 'official/local supplied file' if opts.data else 'public aggregated mirror'
    calendar_summary['data_source'] = summary['data_source']
    calendar_summary['model_selection'] = 'frozen baseline winner, calendar postprocessing only'
    calendar_summary['baseline_cv_proxy'] = summary['cv_proxy']
    calendar_summary['cv_proxy_delta'] = calendar_summary['cv_proxy'] - summary['cv_proxy']
    Path(opts.diagnostics).parent.mkdir(parents=True, exist_ok=True)
    Path(opts.summary).parent.mkdir(parents=True, exist_ok=True)
    daily_diagnostics.to_csv(opts.diagnostics, index=False)
    calendar_rows.to_csv(opts.calendar_diagnostics, index=False)
    with open(opts.calendar_summary, 'w', encoding='utf-8') as out:
        json.dump(calendar_summary, out, ensure_ascii=False, indent=2)
    days = pd.date_range('2014-09-01', periods=30)
    sep = calendar_flags(days)
    sep.insert(0, 'report_date', days.strftime('%Y%m%d'))
    sep['baseline_purchase'] = baseline_forecast['purchase'].to_numpy()
    sep['baseline_redeem'] = baseline_forecast['redeem'].to_numpy()
    sep['calendar_purchase'] = calendar_forecast['purchase'].to_numpy()
    sep['calendar_redeem'] = calendar_forecast['redeem'].to_numpy()
    sep['independent_purchase'] = np.rint(exp03_pred[:, 0]).astype('int64')
    sep['independent_redeem'] = np.rint(exp03_pred[:, 1]).astype('int64')
    sep['exp05_purchase'] = np.rint(exp05_pred[:, 0]).astype('int64')
    sep['exp05_redeem'] = np.rint(exp05_pred[:, 1]).astype('int64')
    sep.to_csv(opts.calendar_september, index=False)
    with open(opts.summary, 'w', encoding='utf-8') as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)
    print('History',len(daily),'days',daily.index[0],daily.index[-1])
    print('Top candidates (proxy score, not official Tianchi score):')
    print(results.head(12).to_string(index=False))
    print('Chosen:',best['name'],best['params'])
    print_diagnostics(summary)
    print('Calendar treatment: cv_proxy={:.4f} (delta={:+.4f}), purchase={:.4f}, redeem={:.4f}'.format(
        calendar_summary['cv_proxy'], calendar_summary['cv_proxy_delta'],
        calendar_summary['purchase_cv_proxy'], calendar_summary['redeem_cv_proxy']))
    for baseline_fold, treatment_fold in zip(summary['folds'], calendar_summary['folds']):
        print('  {}: proxy baseline={:.4f} adjusted={:.4f}; >30% either {} -> {}; max daily {:.2%} -> {:.2%}'.format(
            baseline_fold['start'], .45 * baseline_fold['purchase_proxy'] + .55 * baseline_fold['redeem_proxy'],
            .45 * treatment_fold['purchase_proxy'] + .55 * treatment_fold['redeem_proxy'],
            baseline_fold['either_over30_days'], treatment_fold['either_over30_days'],
            baseline_fold['max_daily_relative_error'], treatment_fold['max_daily_relative_error']))
    print_exp03(exp03_report)
    print('Exp-05 decoupled level/shape: accepted={}, cv_proxy {:.4f}->{:.4f}, '
          'weighted MAPE {:.2%}->{:.2%}, >30 union {}->{}, nondegrading folds {}/4'.format(
              exp05_report['accepted'],
              exp05_report['before']['cv_proxy'], exp05_report['after']['cv_proxy'],
              exp05_report['before']['cv_mape'], exp05_report['after']['cv_mape'],
              exp05_report['old_over30_union'], exp05_report['new_over30_union'],
              exp05_report['nondegrading_folds']))
    for old, new, bias in zip(exp05_report['before']['folds'],
                              exp05_report['after']['folds'],
                              exp05_report['signed_relative_bias']):
        print('  {}: proxy {:.2f}->{:.2f}, purchase {:.2f}->{:.2f}, '
              'redeem {:.2f}->{:.2f}, >30 either {}->{}, '
              'redeem signed bias {:+.2%}->{:+.2%}'.format(
                  old['start'], old['proxy'], new['proxy'],
                  old['purchase_proxy'], new['purchase_proxy'],
                  old['redeem_proxy'], new['redeem_proxy'],
                  old['either_over30_days'], new['either_over30_days'],
                  bias['previous_redeem'], bias['redeem']))
    print('September calendar-sensitive days:')
    print(sep.loc[sep['is_holiday_break'] | sep['is_makeup_workday'] |
                  sep['is_pre_holiday_2d'], [
                      'report_date', 'holiday_name', 'is_makeup_workday',
                      'is_pre_holiday_2d', 'baseline_purchase', 'calendar_purchase',
                      'baseline_redeem', 'calendar_redeem']].to_string(index=False))
    print('Prediction preview:')
    print(forecast.to_string(index=False))
    print('Wrote Exp-05 candidate, guarded Exp-03, frozen baselines and diagnostics to outputs')

if __name__ == '__main__':
    main()