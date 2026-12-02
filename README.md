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

The CI workflow performs 4 historical **30-day walk-forward folds** (May through August 2014), preserving the 69-candidate original baseline selection, pre-published **2013–2014 mainland China holiday/make-up workday correction**, and Exp-03's bounded target-specific blend as frozen comparisons. **Exp-05** instead estimates a robust recent level **independently** of clean weekday shape: 28-day winsorized deseasonalized level, 56-day median when historical upper-tail pulses are strong, and a bounded seven-day drift. It retains the proven holiday/make-up correction and only the coarse month-edge adjustment. Exp-05 becomes the default only if its same-weight four-fold proxy and MAPE improve, at least 3/4 folds do not degrade, both June and July fold proxies strictly improve, and the total number of days with >30% error falls. Otherwise the submission remains Exp-03. The four folds informed development, so the reported CV is not an untouched test set.

`outputs/submission.csv` is the acceptance-gated Exp-05 forecast in the public mirror run; `outputs/exp05_submission.csv`, `outputs/exp05_summary.json`, and `outputs/exp05_diagnostics.csv` preserve the candidate and its full 4-fold diagnostics (including signed bias). `outputs/exp03_submission.csv` and its diagnostic files preserve the frozen Exp-03 comparison. `outputs/calendar_submission.csv` and `outputs/baseline_submission.csv` preserve the original Exp-02 and B0 forecasts (both remain SHA-256 guarded). The original 69-candidate `validation.csv`, legacy diagnostic reports and `calendar_september.csv` remain available; holiday pre/post flags are **audit only**. See `docs/EXPERIMENTS.md` for numerical comparisons and limitations.

**Scoring:** The official contest sums 30 per-day scores for each target, weighting purchase 45%, redemption 55%. The daily score maps relative error monotonically and becomes zero past 30% relative error, but the exact map is undisclosed. The cross-validation `cv_proxy` uses a capped linear stand-in **and must never be represented as official leaderboard points**. The September test labels are never used.

**Data:** The official user-level file can be obtained by registered Tianchi contestants. For convenient public CI reproducibility this code optionally reads the aggregated daily-total CSV from [zhouben3/yuebao-forecast](https://github.com/zhouben3/yuebao-forecast/blob/master/new/date_label.csv). The file is fetched at runtime and **is not committed to this repository**. Its last-day totals are cross-checked against published values. Data mirror provenance is noted; when possible, confirm predictions with the official original CSV.

No Tianchi evaluation submission is automated by this repository. The workflow artifact `submission.csv` must be uploaded through the user's signed-in Tianchi submission form. Neither a GitHub Actions green check nor the offline score proves a leaderboard rank.