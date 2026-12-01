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

The CI workflow performs 4 historical **30-day walk-forward folds** (May through August 2014) and preserves the 69-candidate original baseline selection plus the pre-published **2013–2014 mainland China holiday/make-up workday correction**. Exp-03 then independently selects a conservative **purchase** and **redemption** blend from nine fixed options per target (frozen calendar baseline, or one of four fixed alternatives mixed at 20%/40%). The proposal is used only if its weighted four-fold proxy improves, at least 3/4 folds do not degrade and **no new >30%-error date/target** appears. Otherwise it falls back to the frozen calendar model. Selection uses these same four folds; the reported CV estimate is therefore not an untouched test-set measurement.

`outputs/submission.csv` is the guarded Exp-03 submission candidate. `outputs/calendar_submission.csv` and `outputs/baseline_submission.csv` preserve the frozen Exp-02 and original B0 forecasts respectively (both SHA-256 guarded in CI); `outputs/exp03_submission.csv` duplicates the chosen Exp-03 forecast for experiment tracing. Original `validation.csv`, per-fold baseline/calendar diagnostic reports, Exp-03 `exp03_summary.json`/`exp03_diagnostics.csv`, and `calendar_september.csv` retain comparison and audit detail. The holiday pre/post flags are **audit only**. See `docs/EXPERIMENTS.md` for numerical comparisons and limitations.

**Scoring:** The official contest sums 30 per-day scores for each target, weighting purchase 45%, redemption 55%. The daily score maps relative error monotonically and becomes zero past 30% relative error, but the exact map is undisclosed. The cross-validation `cv_proxy` uses a capped linear stand-in **and must never be represented as official leaderboard points**. The September test labels are never used.

**Data:** The official user-level file can be obtained by registered Tianchi contestants. For convenient public CI reproducibility this code optionally reads the aggregated daily-total CSV from [zhouben3/yuebao-forecast](https://github.com/zhouben3/yuebao-forecast/blob/master/new/date_label.csv). The file is fetched at runtime and **is not committed to this repository**. Its last-day totals are cross-checked against published values. Data mirror provenance is noted; when possible, confirm predictions with the official original CSV.

No Tianchi evaluation submission is automated by this repository. The workflow artifact `submission.csv` must be uploaded through the user's signed-in Tianchi submission form. Neither a GitHub Actions green check nor the offline score proves a leaderboard rank.