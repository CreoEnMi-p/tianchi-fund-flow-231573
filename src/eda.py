"""Exp-04 historical EDA. Only data through August 2014; never changes forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import COLS, FOLDS, backtest, calendar_model, load_daily, simple, regression
from holiday_calendar import HOLIDAY_PERIODS, calendar_flags, adjust_for_calendar
from target_selection import ALTERNATIVES, choose

WEIGHTS = np.array([.15,.20,.30,.35])
TARGETS = ('申购','赎回')


def pct(x):
    return f'{100*x:+.1f}%'


def historical(daily):
    """Explicit safety boundary, including when synthetic input has future rows."""
    return daily.loc[:'2014-08-31',COLS].copy()


def no_trend_calendar(daily, start, name, params):
    """Keep each fitted level/seasonal factor; remove only ratio extrapolation.

    Uses the original simple() output divided by its exact extrapolation factor.
    The same historical predictor is passed to the frozen holiday correction so
    its pre-cutoff reference predictions are also consistent with this ablation.
    """
    start=pd.Timestamp(start)
    hist=daily.loc[daily.index<start]
    dates=pd.date_range(start,periods=30)

    def predict(history, days):
        if name=='ridge':
            return regression(history,days,**params)
        if name!='weekly':
            raise ValueError(f'Unsupported Exp-04 component: {name}')
        raw=simple(history,days,**params)
        m=params['momentum']
        if m<=.5:
            return raw
        d28=history.tail(28).mean().to_numpy()
        p28=history.iloc[-56:-28].mean().to_numpy()
        ratio=np.clip(d28/np.maximum(p28,1),.85,1.15)
        return raw/(ratio**((m-.5)*.55))[None,:]

    return adjust_for_calendar(hist,dates,predict(hist,dates),predict)


def frozen_momentum(daily,best,selection,momentum=None,drop_trend=False):
    """Fixed Exp-03 selection; optionally change level mixing or only trend ratio."""
    preds=[]
    for start in FOLDS:
        def component(name,original):
            args=dict(original)
            if name=='weekly' and momentum is not None:
                args['momentum']=momentum
            if drop_trend:
                return no_trend_calendar(daily,start,name,args)
            return calendar_model(daily,start,name,**args)

        base=component(best['name'],json.loads(best['params']))
        result=base.copy()
        for k,which in enumerate(('purchase','redeem')):
            opt=selection[which]
            if opt['alternative']<0:
                continue
            _,name,args=ALTERNATIVES[opt['alternative']]
            alternative=component(name,args)
            w=opt['blend_weight']
            result[:,k]=(1-w)*base[:,k]+w*alternative[:,k]
        preds.append(result)
    return np.stack(preds)


def pulse_events(daily,k):
    """Retrospective local-same-weekday anomalies; not valid as forecast features."""
    y=daily.iloc[:,k].to_numpy()
    out=[]
    for i in range(28,len(y)):
        neighbors=[y[j] for j in range(max(0,i-28),min(len(y),i+29))
                   if j!=i and abs(j-i)%7==0]
        if len(neighbors)<4:
            continue
        reference=np.median(neighbors)
        ratio=y[i]/max(reference,1)
        if ratio>=1.8 or ratio<=1/1.8:
            impact=(y[i]-reference)/max(np.sum(y[i-27:i+1]),1)
            out.append((abs(np.log(ratio)),i,ratio,impact))
    return out


def score(pred,actual):
    relative=np.abs(pred-actual)/np.maximum(actual,1.)
    target=300*np.mean(1-np.minimum(relative,.3)/.3,axis=1)
    return target,target@np.array([.45,.55]),relative>.3


def errors_section(daily,best):
    report,_,pred=choose(daily,best)
    actual=np.stack([daily.loc[pd.date_range(s,periods=30),COLS].to_numpy() for s in FOLDS])
    no_ratio=frozen_momentum(daily,best,report['selection'],drop_trend=True)
    no_momentum=frozen_momentum(daily,best,report['selection'],momentum=0.)
    target,total,bad=score(pred,actual)
    only_level,level_total,level_bad=score(no_ratio,actual)
    zero_target,zero_total,zero_bad=score(no_momentum,actual)
    details=['| 月份 / 目标 | mean(预测-真实),亿元 | 有符号相对误差均值 / 中位数 | 水位偏差占MSE | 结构RMSE,亿元 | >30% 原→后验均值平移 | 仅外推项贡献 proxy |',
             '|---|---:|---:|---:|---:|---:|---:|']
    pulse_days={daily.index[i] for _,i,_,_ in pulse_events(daily,1)}
    daily_rows=[]
    crossover=['| 月份(赎回) | 原>30% 高估/低估 | 星期分布(一至日) | 假期/调休交集 | 脉冲交集 | 后验平移后原超阈值仍存在 / 新增 | 原超阈值中非假期非脉冲 |',
               '|---|---:|---|---:|---:|---:|---:|']
    examples=[]
    for i,start in enumerate(FOLDS):
        dates=pd.date_range(start,periods=30)
        bias_vector=(pred[i]-actual[i]).mean(axis=0)
        for d,date in enumerate(dates):
            err=pred[i,d]-actual[i,d]
            signed=err/np.maximum(actual[i,d],1)
            daily_rows.append({
                'fold':start,'report_date':date.strftime('%Y%m%d'),
                'purchase_signed_relative_error':float(signed[0]),
                'redeem_signed_relative_error':float(signed[1]),
                'purchase_structural_error_cents':float(err[0]-bias_vector[0]),
                'redeem_structural_error_cents':float(err[1]-bias_vector[1]),
                'purchase_over30':bool(abs(signed[0])>.3),
                'redeem_over30':bool(abs(signed[1])>.3),
            })
        for k,t in enumerate(TARGETS):
            y=actual[i,:,k]
            e=pred[i,:,k]-y
            bias=e.mean()
            shifted=np.maximum(pred[i,:,k]-bias,0)
            after_bad=np.abs(shifted-y)/np.maximum(y,1)>.3
            details.append(f'| {start[5:7]} / {t} | {bias/1e8:+.2f} | '
                           f'{pct(np.mean(e/np.maximum(y,1)))} / {pct(np.median(e/np.maximum(y,1)))} | '
                           f'{30*bias*bias/np.maximum(np.sum(e*e),1):.0%} | {e.std()/1e8:.2f} | '
                           f'{int(bad[i,:,k].sum())}→{int(after_bad.sum())} | {target[i,k]-only_level[i,k]:+.2f} |')
        if i not in (1,2):
            continue
        y=actual[i,:,1]
        e=pred[i,:,1]-y
        flagged=bad[i,:,1]
        shifted=np.maximum(pred[i,:,1]-bias_vector[1],0)
        shifted_bad=np.abs(shifted-y)/np.maximum(y,1)>.3
        mask=calendar_flags(dates)
        holiday=(mask['is_holiday_break']|mask['is_makeup_workday']).to_numpy()
        pulse=np.array([day in pulse_days for day in dates])
        weekday=np.array([int((flagged&(dates.dayofweek==w)).sum()) for w in range(7)])
        remained=flagged&shifted_bad
        new=(~flagged)&shifted_bad
        orphan=flagged&~holiday&~pulse
        crossover.append(f'| {start[:7]} | {int((flagged&(e>0)).sum())}/{int((flagged&(e<0)).sum())} | '
                         f'{"/".join(map(str,weekday))} | {int((flagged&holiday).sum())} | '
                         f'{int((flagged&pulse).sum())} | {int(remained.sum())}/{int(new.sum())} | {int(orphan.sum())} |')
        bad_dates='、'.join(f'{date:%m-%d}({pct(e[j]/max(y[j],1))})'
                          for j,date in enumerate(dates) if flagged[j])
        residual_dates='、'.join(f'{date:%m-%d}' for j,date in enumerate(dates) if shifted_bad[j])
        examples.append(f'{start[5:7]}月原始超阈值赎回日期（括号内为有符号误差）：{bad_dates}。'
                        f'后验均值平移后所有超阈值日期：{residual_dates}。')
    folds=['| 折 | Exp-03 原版 | 水位保持不变、关闭外推 | momentum=0(水位换窗) | 外推贡献 原-无外推 | 水位窗口贡献 无外推-全置零 | >30%并集 原/无外推/全置零 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for i,start in enumerate(FOLDS):
        folds.append(f'| {start[:7]} | {total[i]:.2f} | {level_total[i]:.2f} | {zero_total[i]:.2f} | '
                     f'{total[i]-level_total[i]:+.2f} | {level_total[i]-zero_total[i]:+.2f} | '
                     f'{int(bad[i].any(axis=1).sum())}/{int(level_bad[i].any(axis=1).sum())}/'
                     f'{int(zero_bad[i].any(axis=1).sum())} |')
    june=actual[1,:,1]
    peak=int(np.argmax(june))
    explanation=(f'6月赎回平均低估 {abs((pred[1,:,1]-june).mean())/1e8:.2f}亿元；'
                 f'6/25赎回真实峰值 {june[peak]/1e8:.2f}亿元（当月日均的 {june[peak]/june.mean():.2f}倍）。'
                 '7月赎回出现持续性高估；同月MSE的水位占比仅是代数分解，'
                 '并非这些超阈值天数的因果归因。跨表关联显示哪些异常与周次、假日、历史脉冲重叠，'
                 '其余日期只能归为未被上述标签解释的结构误差。')
    return (details,folds,float(WEIGHTS@total),float(WEIGHTS@level_total),
            float(WEIGHTS@zero_total),report,explanation,crossover,examples,
            pd.DataFrame(daily_rows))


def monthly_section(daily):
    rows=['| 月份 | 申购均值(亿元) | 赎回均值(亿元) | 申购CV | 赎回CV | 净流入(亿元) |',
          '|---|---:|---:|---:|---:|---:|']
    means=[]
    for month,part in daily.groupby(daily.index.to_period('M')):
        avg=part.mean().to_numpy()
        cv=part.std(ddof=0).to_numpy()/np.maximum(avg,1)
        net=(part.iloc[:,0]-part.iloc[:,1]).sum()/1e8
        means.append((str(month),avg))
        rows.append(f'| {month} | {avg[0]/1e8:.2f} | {avg[1]/1e8:.2f} | {cv[0]:.2f} | {cv[1]:.2f} | {net:+.1f} |')
    x=np.log(np.stack([v for _,v in means]))
    n=len(x)
    def sse(a,b):
        v=x[a:b]
        return float(((v-v.mean(axis=0))**2).sum())
    original=sse(0,n)
    cost,i,j=min((sse(0,i)+sse(i,j)+sse(j,n),i,j) for i in range(3,n-5) for j in range(i+3,n-2))
    last=np.stack([v for _,v in means[j:]])
    stable=np.stack([v for m,v in means if m>='2014-04'])
    note=(f'描述性三段水位拟合的断点在 **{means[i][0]}、{means[j][0]}**；'
          f'相较单一常数水位，月度对数均值 SSE 降低 {(original-cost)/original:.1%}。'
          f'最近 {n-j} 月的月均值变异系数为申购 {last[:,0].std()/last[:,0].mean():.1%}、'
          f'赎回 {last[:,1].std()/last[:,1].mean():.1%}。'
          f'以2014-04为候选近期稳定起点，4–8月月均值的CV为申购'
          f'{stable[:,0].std()/stable[:,0].mean():.1%}、赎回'
          f'{stable[:,1].std()/stable[:,1].mean():.1%}；'
          f'赎回月均值范围 {stable[:,1].min()/1e8:.2f}–{stable[:,1].max()/1e8:.2f}亿元，'
          '其中6月显著偏高。申购较稳定，不代表两目标已同时平稳；'
          '断点是回顾性描述，不能用作统计平稳性的证明。')
    return rows,note


def eta2(y,groups):
    ss=np.sum((y-y.mean())**2)
    if ss==0:
        return 0.
    fitted=np.empty_like(y)
    for v in np.unique(groups):
        fitted[groups==v]=y[groups==v].mean()
    return 1-float(((y-fitted)**2).sum()/ss)


def cross_month_r2(y,groups,months):
    fitted=np.zeros_like(y)
    for month in np.unique(months):
        out=months==month
        for group in np.unique(groups[out]):
            inside=(~out)&(groups==group)
            n=inside.sum()
            fitted[out&(groups==group)]=y[inside].mean()*n/(n+8) if n else 0
    return 1-float(((y-fitted)**2).sum()/np.maximum((y*y).sum(),1e-12))


def chronological_shape_r2(y,groups,months,first='2014-05'):
    """Train each 2014-05..08 month using *earlier months*, still hindsight centered."""
    sample=months>=first
    fitted=np.zeros_like(y)
    for month in np.unique(months[sample]):
        held=months==month
        for cat in np.unique(groups[held]):
            train=(months<month)&(groups==cat)
            n=train.sum()
            fitted[held&(groups==cat)]=y[train].mean()*n/(n+8) if n else 0
    return 1-float(((y[sample]-fitted[sample])**2).sum()/max((y[sample]**2).sum(),1e-12))


def calendar_section(daily):
    dates=daily.index
    months=dates.to_period('M').astype(str).to_numpy()
    w=dates.dayofweek.to_numpy()
    d=dates.day.to_numpy()
    rows=['| 目标 | weekday η² | day-of-month η² | weekday 跨月R² | day-of-month 跨月R² | 月初≤3 / 10 / 15 / 20 / 月末≥28 残差中位数 |',
          '|---|---:|---:|---:|---:|---|']
    stability=[]
    forward=[]
    for k,target in enumerate(TARGETS):
        log=np.log(np.maximum(daily.iloc[:,k].to_numpy(),1))
        y=log-pd.Series(log).groupby(months).transform('mean').to_numpy()
        effects=[pct(np.expm1(np.median(y[mask]))) for mask in (d<=3,d==10,d==15,d==20,d>=28)]
        forward.append(f'{target} 2014-05～08逐月仅用过去月份训练：'
                       f'weekday R²={chronological_shape_r2(y,w,months):+.3f}，'
                       f'day-of-month R²={chronological_shape_r2(y,d,months):+.3f}')
        rows.append(f'| {target} | {eta2(y,w):.1%} | {eta2(y,d):.1%} | '
                    f'{cross_month_r2(y,w,months):+.3f} | {cross_month_r2(y,d,months):+.3f} | '
                    f'{" / ".join(effects)} |')
        for label,g in (('星期',w),('月内日期',d)):
            overall={v:y[g==v].mean() for v in np.unique(g)}
            frac=[]
            for v in overall:
                signs=[]
                for month in np.unique(months):
                    select=(months==month)&(g==v)
                    if select.any():
                        signs.append(np.sign(y[select].mean())==np.sign(overall[v]))
                frac.append(np.mean(signs))
            stability.append(f'{target} {label}类别的跨月效应符号一致率中位数：{np.median(frac):.0%}。')
    return rows,stability,forward


def pulse_section(daily):
    flags=calendar_flags(daily.index)
    schedule=(flags['is_holiday_break'] | flags['is_makeup_workday']).to_numpy()
    rows=['| 目标 | 方向 | 历史日期 | 对邻近同星期中位数倍率 | 对近28日均值的相对影响 |',
          '|---|---|---|---:|---:|']
    summary=[]
    for k,target in enumerate(TARGETS):
        out=pulse_events(daily,k)
        high=sorted((z for z in out if z[2]>=1.8),reverse=True)
        low=sorted((z for z in out if z[2]<=1/1.8),reverse=True)
        overlap=sum(bool(schedule[i]) for _,i,_,_ in out)
        summary.append(f'{target}异常脉冲 {len(out)} 天（高{len(high)}、低{len(low)}），'
                       f'其中 {overlap} 天和已知假期或调休日重合；'
                       '这类天数不宜未经区分直接当作独立业务异常。')
        for direction,group in (('高峰',high[:3]),('低谷',low[:3])):
            for _,i,ratio,impact in group:
                rows.append(f'| {target} | {direction} | {daily.index[i]:%Y-%m-%d} | '
                            f'{ratio:.2f}× | {pct(impact)} |')
    return rows,summary


def holiday_section(daily):
    dates=daily.index
    flags=calendar_flags(dates)
    good=(~flags['is_holiday_break']&~flags['is_makeup_workday']).to_numpy()
    month=dates.to_period('M').astype(str).to_numpy()
    week=dates.dayofweek.to_numpy()
    v=daily.to_numpy()
    residual=np.full_like(v,np.nan,dtype=float)
    for i in range(len(v)):
        compare=(month==month[i])&(week==week[i])&good
        if compare.sum()>=2:
            residual[i]=v[i]/np.median(v[compare],axis=0)-1
    allowed={'2013-mid-autumn','2013-national','2014-qingming','2014-labor','2014-dragon'}
    rows=['| 假期 | 前1–3天申购 / 赎回中位偏离 (n) | 后1–3天申购 / 赎回中位偏离 (n) |',
          '|---|---|---|']
    for name,start,end in HOLIDAY_PERIODS:
        if name not in allowed:
            continue
        cells=[]
        for anchor,step in ((start,-1),(end,1)):
            days=[pd.Timestamp(anchor)+pd.Timedelta(days=step*t) for t in (1,2,3)]
            ix=dates.get_indexer(days)
            z=residual[ix[ix>=0]]
            def f(k):
                goodz=z[:,k][np.isfinite(z[:,k])]
                return f'{pct(np.median(goodz))} (n={len(goodz)})' if len(goodz) else 'NA (n=0)'
            cells.append(f'{f(0)} / {f(1)}')
        rows.append(f'| {name} | {cells[0]} | {cells[1]} |')
    return rows


def interaction_section(daily):
    values=daily.to_numpy()
    log=np.log(np.maximum(values,1))
    months=daily.index.to_period('M').astype(str).to_numpy()
    weekday=daily.index.dayofweek.to_numpy()
    r=log.copy()
    for k in range(2):
        r[:,k]-=pd.Series(r[:,k]).groupby(months).transform('mean').to_numpy()
        r[:,k]-=pd.Series(r[:,k]).groupby(weekday).transform('mean').to_numpy()
    def corr(a,b):
        return float(np.corrcoef(a,b)[0,1])
    def lag(k):
        return corr(r[:-k,0],r[k:,1]) if k>0 else (corr(r[-k:,0],r[:k,1]) if k<0 else corr(r[:,0],r[:,1]))
    z={k:lag(k) for k in range(-7,8)}
    peak=max(z,key=lambda k:abs(z[k]))
    flow=(values[:,0]-values[:,1]).sum()/1e8
    vol=np.std(np.diff(log,axis=0)[-28:],axis=0)
    # Diagnostic sensitivity: post-April 2014 near-stable period excludes
    # 2013 National Day, 2014 Spring Festival and all within-period breaks.
    flags=calendar_flags(daily.index)
    valid=((daily.index>=pd.Timestamp('2014-04-01')) &
           ~(flags['is_holiday_break']|flags['is_makeup_workday']).to_numpy())
    clean_r=log.copy()
    for k in range(2):
        for month in np.unique(months[valid]):
            inside=valid&(months==month)
            clean_r[inside,k]-=log[inside,k].mean()
        for day in np.unique(weekday[valid]):
            inside=valid&(weekday==day)
            clean_r[inside,k]-=clean_r[inside,k].mean()

    def clean_lag(k):
        source=np.arange(max(0,-k),min(len(log),len(log)-k))
        dest=source+k
        both=valid[source]&valid[dest]
        return corr(clean_r[source[both],0],clean_r[dest[both],1]),int(both.sum())
    stable={k:clean_lag(k) for k in (-2,-1,0,1,2)}
    return [
        f'原始同日 log 相关 **{corr(log[:,0],log[:,1]):+.3f}**；去月水位、星期后同日相关 **{z[0]:+.3f}**。',
        '滞后系数（lag +k 代表申购当天与 k 天后赎回）：'+
        '；'.join(f'{k:+d}：{z[k]:+.3f}' for k in (-7,-2,-1,0,1,2,7))+'。',
        f'-7～+7 天绝对相关最大在 lag {peak:+d}（r={z[peak]:+.3f}），属于探索性筛选，非因果证明。',
        '稳态候选窗口2014-04～08，剔除全部假期/调休且**一对日期均合格**、'
        '在有效样本内重新去月水位+星期后的滞后相关：'+
        '；'.join(f'lag {k:+d}: r={stable[k][0]:+.3f} (n={stable[k][1]})' for k in (-2,-1,0,1,2))+'。'
        '该窗口本身不含2013国庆和2014春节，减少长假同步波动混杂，但不是因果或可部署预测增益。',
        f'全历史累计净流入 **{flow:+.1f} 亿元**；最近28天日 log 变动标准差（申购 / 赎回）'
        f' **{vol[0]:.3f} / {vol[1]:.3f}**。'
    ]


def generate(daily,source,daily_output=None):
    daily=historical(daily)
    assert daily.index.min()==pd.Timestamp('2013-07-01')
    assert daily.index.max()==pd.Timestamp('2014-08-31')
    best=backtest(daily).iloc[0]
    errors,ablation,mainproxy,without_trend,without_momentum,report,explanation,crossover,cross_dates,daily_errors=errors_section(daily,best)
    if daily_output is not None:
        detail_path=Path(daily_output)
        detail_path.parent.mkdir(parents=True,exist_ok=True)
        daily_errors.to_csv(detail_path,index=False)
    months,breakinfo=monthly_section(daily)
    calendar,stability,forward=calendar_section(daily)
    pulses,pulsesums=pulse_section(daily)
    holidays=holiday_section(daily)
    interaction=interaction_section(daily)
    doc=[
        '# Exp-04：专项 EDA 与四折有符号误差归因','',
        f'数据：**{source}**；历史 {daily.index.min():%Y-%m-%d}～{daily.index.max():%Y-%m-%d}（{len(daily)}天）。'
        '禁止读取2014-09任何真实标签。金额单位：分（表中换算亿元）。','',
        '模型：复用现役 backtest、target_selection.choose 和 calendar_model，'
        '保持原有5–8月各30天、折权重0.15/0.20/0.30/0.35、目标权重0.45/0.55不变。'
        '所有 CV proxy 只是本地线性代理，不是天池官方分数。','',
        '## 1. Exp-03 误差水位与动量消融','',
        f'四折 cv_proxy **{mainproxy:.4f}**（申购 {report["independent"]["purchase_cv_proxy"]:.4f}、'
        f'赎回 {report["independent"]["redeem_cv_proxy"]:.4f}），'
        f'加权 MAPE **{report["independent"]["cv_mape"]:.2%}**。','',
        '正偏差为预测高估。水位偏差占MSE=30×mean(预测−真实)²/Σ(预测−真实)²，'
        '结构RMSE=std(预测−真实)。全折后验均值平移诊断（非部署）使用本折所有真值计算 '
        'pred−mean(pred−true)，仅在固定加性平移下最小化金额MSE；'
        '绝非相对误差、>30%日期数或proxy的上界，不能部署或拿来宣称提分。','',
        *errors,'',explanation,'',
        '6–7月赎回>30%失分日交叉（星期分布依次周一至周日；脉冲使用全历史前后28日同星期回顾性检测，均非因果归因）：','',
        *crossover,'',*cross_dates,'',
        '5–8月逐日签名相对误差、去整折水位后的结构残差及>30%标记，'
        '可复现地导出到 outputs/eda_daily.csv（120行，无9月真值）。','',
        '三组对照保持同一Exp-03选模、融合系数、相同四折：原版；'
        '固定各子模型的原有level（主模型是近28日均值）、weekday/月内形状，'
        '**仅剥离趋势外推乘子** ratio 的 (momentum−0.5)×0.55 次幂；'
        '以及将所有weekly子模型的momentum设为0、令水位回到各自窗口的衰减中心。'
        '假期参考预测也采用对应消融，避免校准口径不一致。各项代理分差可相加，但不应混称趋势贡献：','',
        *ablation,'',
        f'四折加权纯外推项净贡献 **{mainproxy-without_trend:+.2f} proxy**；'
        f'保留无外推模型但将28日水位切换至衰减长窗的净差值 **{without_trend-without_momentum:+.2f} proxy**。'
        '后一项是水位窗口敏感性，不可归功于ratio趋势；逐折方向可能不同。','',
        '## 2. 历史水位、断点与异常脉冲','',
        *months,'',breakinfo,'',
        '脉冲定义：历史某日与前后各28天的相同星期日中位数相比，大于等于1.8倍或'
        '小于等于其倒数（至少4个邻近日，且该日已有完整28天历史）。对近28日均值影响=(实际−局部基准)/该28天真实金额之和。'
        '这里只能回顾性诊断；建模时不能用未来邻近日来检测。','',
        *pulsesums,'',*pulses,'',
        '异常日期可能是业务活动、周期结构或数据波动，未获得外部事件证据前不赋予原因。','',
        '## 3. 星期、月内日期与节假日','',
        '每月对log(金额)去除本月平均log水平。η²衡量单一分类因子解释的方差比例，'
        '星期与日期的η²不是互斥分解、不能相加。跨月R²采用leave-one-month-out，'
        '只用其他月份的类别均值并按 n/(n+8) 收缩来解释留出月份的去月水位残差，'
        'R²≤0说明跨月效果不如零预测。这是**后验形状稳定性R²**：'
        '留出月本身的真实log均值被用于中心化，且常规LOMO训练集可能包含更晚月份，'
        '因此绝非按折前可得信息进行的部署预测R²。','',
        *calendar,'',*stability,'',*forward,'',
        '即便严格只用更早的月份估计类别形状，以上近期R²仍用到了留出月真实均值。'
        '月内日期信号尤其不稳，Exp-05中只能作为受限待验证假设。','',
        '节前/节后1–3天实际偏离（比较同月同星期的非假日/非调休日中位数，'
        '假期之间不可简单合并，样本少且存在混杂）：','',
        *holidays,'',
        '2014-09风险只依据事前可知日历：09-08中秋假期、09-28周日调休上班、'
        '09-29/30国庆节前两天。没有这些日期的真实金额，也没有足够样本确定幅度。','',
        '## 4. 申购-赎回交互与净流入','',
        *interaction,'',
        '公开镜像只提供日总量，不含官方用户子项、收益率或Shibor；'
        '因此不宣称用户级流量或利率的相关性。可通过 --data 指向本地官方'
        'user_balance_table.csv 同口径重跑聚合诊断，但本脚本不猜测其他官方表结构。','',
        '## 5. Exp-05 待验证假设（优先级从高到低）','',
        '1. **水位与日内形状解耦**：比较稳健近28/56日水位、分目标漂移和独立星期形状；'
        '优先看逐折有符号偏差及>30%日期是否同时改善。',
        '2. **赎回独立时变状态**：检验赎回侧净流入/滞后残差信号能否跨折改善，'
        '必须保持验证切分与零分日保护。30天一次性预测时，无法获得目标月每日真实申购额，'
        '因此lag 0/+1/+2的申购真值不能直接用作预测期赎回特征；只能尝试截至折起点可见的历史状态。',
        '3. **只激活可跨月稳定的月内/调休日因子**：对月初、10/15/20日、月末先跨月检验；'
        '节日标记只来自折起点之前已公开日历。','',
        '复现：python src/eda.py --output docs/EDA_REPORT.md 。'
        '该脚本不会修改现役预测、提交文件和SHA-256守卫。',''
    ]
    return '\n'.join(doc)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default=None,help='Optional official user_balance_table.csv; absent uses public mirror')
    p.add_argument('--output',default='docs/EDA_REPORT.md')
    p.add_argument('--daily-output',default='outputs/eda_daily.csv')
    a=p.parse_args()
    data=load_daily(a.data)
    source='本地提供的用户明细或聚合数据（需要核对具体来源）' if a.data else '公开日聚合镜像 zhouben3/yuebao-forecast/new/date_label.csv'
    output=generate(data,source,daily_output=a.daily_output)
    target=Path(a.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(output,encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
