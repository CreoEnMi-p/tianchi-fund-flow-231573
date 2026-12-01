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

The CI workflow runs the same model, performs 4 historical **30-day walk-forward folds** (May through August 2014), tunes simple weekday and regularized ridge forecasts, writes `outputs/validation.csv`, and produces `outputs/submission.csv` as a downloadable workflow artifact.

**Scoring:** The official contest sums 30 per-day scores for each target, weighting purchase 45%, redemption 55%. The daily score maps relative error monotonically and becomes zero past 30% relative error, but the exact map is undisclosed. The cross-validation `cv_proxy` uses a capped linear stand-in **and must never be represented as official leaderboard points**. The September test labels are never used.

**Data:** The official user-level file can be obtained by registered Tianchi contestants. For convenient public CI reproducibility this code optionally reads the aggregated daily-total CSV from [zhouben3/yuebao-forecast](https://github.com/zhouben3/yuebao-forecast/blob/master/new/date_label.csv). The file is fetched at runtime and **is not committed to this repository**. Its last-day totals are cross-checked against published values. Data mirror provenance is noted; when possible, confirm predictions with the official original CSV.

No Tianchi evaluation submission is automated by this repository. The workflow artifact `submission.csv` must be uploaded through the user's signed-in Tianchi submission form. Neither a GitHub Actions green check nor the offline score proves a leaderboard rank.