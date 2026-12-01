# Tianchi 231573 — Purchase and Redemption Forecasting

[Competition](https://tianchi.aliyun.com/competition/entrance/231573/information)

Predict aggregate purchase and redemption amounts (cents) for **2014-09-01 through 2014-09-30**. The required submission has **30 lines, 3 comma-separated integers per line, no header**: `report_date,purchase,redeem` (the strings here describe the columns, not a CSV header).

## Run

```sh
python -m pip install -r requirements.txt
python src/forecast.py --data data/user_balance_table.csv
# Or, for aggregate-only reproducibility, omit --data to download a public GitHub mirror of *historical daily totals*:
python src/forecast.py
```

The CI workflow performs 4 historical **30-day walk-forward folds** (May through August 2014), selects the original weekday/ridge candidate on an unchanged `cv_proxy` grid, then applies a pre-published **2013–2014 mainland China holiday/make-up workday correction** to that frozen winner. It writes `outputs/validation.csv` (unchanged baseline selection), `outputs/baseline_submission.csv` (original forecast, SHA-256 guarded), and `outputs/submission.csv` (holiday-adjusted submission candidate). Baseline and adjusted per-fold diagnostics are saved separately (`diagnostic_summary.json`, `calendar_summary.json`, and corresponding daily CSVs). `outputs/calendar_september.csv` shows known holiday flags, baseline forecasts and corrected forecasts; pre/post-holiday flags are **audit only**, not tuned multipliers. See `docs/EXPERIMENTS.md` Exp-02 for exact comparison and limitations.

**Scoring:** The official contest sums 30 per-day scores for each target, weighting purchase 45%, redemption 55%. The daily score maps relative error monotonically and becomes zero past 30% relative error, but the exact map is undisclosed. The cross-validation `cv_proxy` uses a capped linear stand-in **and must never be represented as official leaderboard points**. The September test labels are never used.

**Data:** The official user-level file can be obtained by registered Tianchi contestants. For convenient public CI reproducibility this code optionally reads the aggregated daily-total CSV from [zhouben3/yuebao-forecast](https://github.com/zhouben3/yuebao-forecast/blob/master/new/date_label.csv). The file is fetched at runtime and **is not committed to this repository**. Its last-day totals are cross-checked against published values. Data mirror provenance is noted; when possible, confirm predictions with the official original CSV.

No Tianchi evaluation submission is automated by this repository. The workflow artifact `submission.csv` must be uploaded through the user's signed-in Tianchi submission form. Neither a GitHub Actions green check nor the offline score proves a leaderboard rank.