"""Exp-06: local-only official-table audit and cutoff-safe residual experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from forecast import COLS, FOLDS, MIRROR_URL

BEGIN = pd.Timestamp("2013-07-01")
END = pd.Timestamp("2014-09-01")
DAYS = pd.date_range(BEGIN, END - pd.Timedelta(days=1))
AMOUNTS = COLS + ["tBalance", "consume_amt", "transfer_amt", "direct_purchase_amt", "share_amt"]
YIELDS = ["mfd_daily_yield", "mfd_7daily_yield"]
SHIBOR = ["Interest_O_N", "Interest_1_W"]
FILES = ["user_balance_table.csv", "mfd_day_share_interest.csv",
         "mfd_bank_shibor.csv", "user_profile_table.csv"]
WEIGHTS = np.array([.15, .20, .30, .35])
GROUPS = {"yield": slice(0, 2), "shibor": slice(2, 4),
          "structure": slice(4, 8), "all": slice(0, 8)}


def dates(series):
    return pd.to_datetime(series, format="%Y%m%d", errors="raise")


def amounts(frame, cols):
    # Monetary fields are integer cents; reject rather than silently impute.
    numeric = frame[cols].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
        raise ValueError("Invalid monetary amounts")
    return numeric.astype("int64")


def load_balance(path):
    parts = []
    for chunk in pd.read_csv(path, usecols=["report_date", *AMOUNTS],
                             dtype=str, chunksize=200_000):
        idx = dates(chunk["report_date"])
        mask = (idx >= BEGIN) & (idx < END)
        # Never convert or aggregate September monetary values.
        historical = amounts(chunk.loc[mask], AMOUNTS)
        historical.index = pd.DatetimeIndex(idx[mask])
        parts.append(historical.groupby(level=0).sum())
    daily = pd.concat(parts).groupby(level=0).sum().sort_index()
    if not daily.index.equals(DAYS):
        raise ValueError("Official history must cover exactly 427 calendar days")
    return daily


def load_mirror(path=None):
    def read(source):
        frame = pd.read_csv(source, dtype=str, usecols=["report_date", *COLS])
        idx = dates(frame["report_date"])
        mask = (idx >= BEGIN) & (idx < END)
        result = amounts(frame.loc[mask], COLS)
        result.index = pd.DatetimeIndex(idx[mask])
        result = result.sort_index()
        if not result.index.equals(DAYS):
            raise ValueError("Mirror must contain exactly one row for each historical day")
        return result
    if path is not None:
        return read(path)
    with urlopen(MIRROR_URL, timeout=40) as response:
        return read(response)


def audit(balance, mirror):
    if not balance.index.equals(DAYS) or not mirror.index.equals(DAYS):
        raise ValueError("Audit requires the full fixed 427-day history")
    difference = balance[COLS] - mirror[COLS]
    report = pd.concat({"official": balance[COLS], "mirror": mirror[COLS],
                        "difference": difference}, axis=1)
    report.columns = ["_".join(column) for column in report.columns]
    report.index.name = "report_date"
    summary = {"days": len(report), "matching_days": int((difference == 0).all(axis=1).sum()),
               "mismatching_days": int((difference != 0).any(axis=1).sum()),
               "max_absolute_difference_cents": difference.abs().max().to_dict()}
    return summary, report


def load_rates(path, cols):
    frame = pd.read_csv(path, dtype=str, usecols=["mfd_date", *cols])
    idx = dates(frame["mfd_date"])
    # Date-only availability audit; September values are never converted or used.
    september_rows = int(((idx >= END) & (idx < END + pd.Timedelta(days=30))).sum())
    mask = (idx >= BEGIN) & (idx < END)
    historical = frame.loc[mask, cols].apply(pd.to_numeric, errors="raise")
    historical.index = pd.DatetimeIndex(idx[mask])
    historical = historical.sort_index()
    if historical.empty or historical.index.has_duplicates or not np.isfinite(historical.to_numpy()).all():
        raise ValueError(f"Invalid rate history: {path.name}")
    return historical, {"historical_rows": len(historical),
                        "last_historical_date": str(historical.index.max().date()),
                        "september_date_rows_only": september_rows}


def state(balance, yields, shibor, start):
    """All state statistics are computed from two disjoint pre-cutoff 28-day windows."""
    start = pd.Timestamp(start)
    def windows(frame):
        h = frame.loc[(frame.index >= start - pd.Timedelta(days=56)) & (frame.index < start)]
        recent = h.loc[h.index >= start - pd.Timedelta(days=28)]
        prior = h.loc[h.index < start - pd.Timedelta(days=28)]
        if min(len(recent), len(prior)) < 10:
            raise ValueError(f"Insufficient historical observations at {start.date()}")
        return recent, prior
    def rate_delta(frame):
        recent, prior = windows(frame)
        return (recent.mean() - prior.mean()).to_numpy()
    def structure(frame):
        s = frame.sum()
        if s["total_redeem_amt"] <= 0 or s["total_purchase_amt"] <= 0 or s["tBalance"] <= 0:
            raise ValueError("Undefined structure ratios")
        return np.array([np.log(frame["tBalance"].mean()),
                         s["consume_amt"] / s["total_redeem_amt"],
                         s["direct_purchase_amt"] / s["total_purchase_amt"],
                         s["share_amt"] / s["total_purchase_amt"]])
    a, b = windows(balance)
    # Consumption and transfer shares are complementary: use consumption only.
    return np.concatenate([rate_delta(yields), rate_delta(shibor), structure(a) - structure(b)])


def baseline(balance, start):
    # Exp-05 is a dependency, not a reason to silently substitute Exp-03.
    from forecast import calendar_model
    history = balance.loc[balance.index < pd.Timestamp(start), COLS].astype(float)
    return calendar_model(history, start, "decoupled")


def residual_training(balance, yields, shibor, start, predictor=baseline):
    start = pd.Timestamp(start)
    xs, ys = [], []
    # Non-overlapping monthly 30-day residuals; every label predates the cutoff.
    for origin in pd.date_range("2013-11-01", start, freq="MS", inclusive="left"):
        future = pd.date_range(origin, periods=30)
        if future[-1] >= start:
            continue
        pred = predictor(balance.loc[balance.index < origin], origin)
        actual = balance.loc[future, COLS].to_numpy()
        xs.append(state(balance, yields, shibor, origin))
        ys.append(np.log(np.maximum(actual.mean(axis=0), 1) /
                         np.maximum(pred.mean(axis=0), 1)))
    return np.asarray(xs), np.asarray(ys)


def corrected_predictions(balance, yields, shibor, start, predictor=baseline):
    start = pd.Timestamp(start)
    h = balance.loc[balance.index < start]
    y = yields.loc[yields.index < start]
    s = shibor.loc[shibor.index < start]
    base = predictor(h, start)
    x, target = residual_training(h, y, s, start, predictor)
    if len(x) < 4:
        raise ValueError("At least four completed historical months required")
    current = state(h, y, s, start)
    # Center on training-only means, no intercept (no unconditional level correction).
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    z = (x - x.mean(axis=0)) / scale
    now = (current - x.mean(axis=0)) / scale
    result = {"baseline": base}
    for name, cols in GROUPS.items():
        design = z[:, cols]
        coef = np.linalg.solve(design.T @ design + 8 * np.eye(design.shape[1]),
                               design.T @ target)
        log_adjustment = np.clip(now[cols] @ coef, np.log(.9), np.log(1.1))
        result[name] = base * np.exp(log_adjustment)
    return result


def evaluate(balance, yields, shibor, predictor=baseline):
    rows = {name: [] for name in ["baseline", *GROUPS]}
    for start in FOLDS:
        actual = balance.loc[pd.date_range(start, periods=30), COLS].to_numpy()
        for name, pred in corrected_predictions(balance, yields, shibor, start, predictor).items():
            rel = np.abs(pred - actual) / np.maximum(actual, 1)
            proxy = (1 - np.minimum(rel, .30) / .30).mean(axis=0) * 300
            mape = rel.mean(axis=0)
            rows[name].append({"start": start, "purchase_proxy": float(proxy[0]),
                               "redeem_proxy": float(proxy[1]), "proxy": float(proxy @ [.45, .55]),
                               "mape": float(mape @ [.45, .55]),
                               "max_daily_relative_error": float(rel.max()),
                               "over30_union": int((rel > .30).any(axis=1).sum())})
    summary = {}
    for name, folds in rows.items():
        def weighted(key):
            return float(WEIGHTS @ [f[key] for f in folds])
        summary[name] = {"cv_proxy": weighted("proxy"), "cv_mape": weighted("mape"),
                         "purchase_cv_proxy": weighted("purchase_proxy"),
                         "redeem_cv_proxy": weighted("redeem_proxy"),
                         "worst_fold_proxy": min(f["proxy"] for f in folds),
                         "max_daily_relative_error": max(f["max_daily_relative_error"] for f in folds),
                         "over30_union": sum(f["over30_union"] for f in folds), "folds": folds}
    base = summary["baseline"]
    for name in GROUPS:
        arm = summary[name]
        arm["nondegrading_folds"] = sum(a["proxy"] >= b["proxy"]
                                        for a, b in zip(arm["folds"], base["folds"]))
        arm["passes_exploratory_gate"] = bool(
            arm["cv_proxy"] > base["cv_proxy"] and arm["cv_mape"] < base["cv_mape"]
            and arm["worst_fold_proxy"] > base["worst_fold_proxy"]
            and arm["over30_union"] <= base["over30_union"] and arm["nondegrading_folds"] >= 3)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--mirror", type=Path, help="Local copy of historical aggregate mirror")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    missing = [name for name in FILES if not (args.data_dir / name).is_file()]
    if FILES[0] in missing:
        print("SKIPPED: official balance file absent; no audit or experiment run.")
        return
    balance = load_balance(args.data_dir / FILES[0])
    check, report = audit(balance, load_mirror(args.mirror))
    # Keep all derived outputs out of git.
    out = Path("data") / "exp06"
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "daily_audit.csv", date_format="%Y%m%d")
    (out / "audit.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(json.dumps(check, indent=2))
    if check["mismatching_days"]:
        raise SystemExit("Daily totals differ: inspect data/exp06/daily_audit.csv before modeling.")
    if args.audit_only:
        return
    if missing:
        print("SKIPPED: missing official tables:", ", ".join(missing))
        return
    yields, yield_info = load_rates(args.data_dir / FILES[1], YIELDS)
    shibor, shibor_info = load_rates(args.data_dir / FILES[2], SHIBOR)
    # Profile is only checked for schema; undated demographics are not used as temporal features.
    if "user_id" not in pd.read_csv(args.data_dir / FILES[3], nrows=0).columns:
        raise ValueError("Official profile must contain user_id")
    if not (Path(__file__).parent / "decoupled.py").is_file():
        print("SKIPPED: merge Exp-05 (#10) before the residual experiment.")
        return
    results = {"data_source": "official local tables; exact daily mirror agreement",
               "availability": {"yield": yield_info, "shibor": shibor_info,
                                "september_values_used": False},
               "comparison": evaluate(balance, yields, shibor)}
    (out / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
