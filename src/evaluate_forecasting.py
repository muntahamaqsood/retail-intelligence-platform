r"""
Walk-forward evaluation of weekly demand forecasts.

Save as  src/evaluate_forecasting.py  and run from the project root:
    .\.venv\Scripts\python.exe src\evaluate_forecasting.py

Needs: pandas, numpy, scikit-learn, matplotlib
    .\.venv\Scripts\python.exe -m pip install scikit-learn matplotlib

Method
  * Test period: every modelled week from TEST_START onward (2011).
  * For each test week, the models are trained on earlier weeks only, using an expanding window, and predict that week. The expected-trading-days 
    feature uses weekdays inferred from the full dataset, including the evaluation period.
  * Baselines: previous week, 4-week moving average, same week last year.
  * Models: Linear Regression and Random Forest.
  * lag_52 is a baseline only: too few training rows have it before the test period.
  * Metrics: MAE, RMSE, sMAPE; skill vs previous-week baseline; win rate; Sep-Nov MAE.

Outputs: reports/forecast_evaluation.csv, reports/forecast_predictions.csv,
         reports/forecast_<variant>.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

VARIANTS = ["all", "adjusted", "excl_dup"]
TEST_START = pd.Timestamp("2011-01-01")
LINEAR_FEATURES = ["lag_1", "lag_2", "roll_mean_4", "week_sin", "week_cos",
                   "expected_trading_days"]
FOREST_FEATURES = ["lag_1", "lag_2", "roll_mean_4", "iso_week", "expected_trading_days"]
MODELS = ["prev_week", "moving_avg_4", "same_week_last_year",
          "linear_regression", "random_forest"]
SEED = 42


def smape(y, p) -> float:
    denom = np.abs(y) + np.abs(p)
    ratios = np.zeros_like(denom, dtype=float)
    np.divide(
        2 * np.abs(y - p),
        denom,
        out=ratios,
        where=denom != 0,
    )
    return float(np.mean(ratios) * 100)


def mae(y, p) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i in df.index[df["week_start"] >= TEST_START]:
        week = df.loc[i, "week_start"]
        train = df[df["week_start"] < week]          # strictly earlier weeks only
        test = df.loc[[i]]

        lin = LinearRegression().fit(train[LINEAR_FEATURES], train["target"])
        rf = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=SEED,
        ).fit(train[FOREST_FEATURES], train["target"])
        rows.append({
            "week_start": week,
            "actual": float(test["target"].iloc[0]),
            "train_rows": len(train),
            "prev_week": float(test["lag_1"].iloc[0]),
            "moving_avg_4": float(test["roll_mean_4"].iloc[0]),
            "same_week_last_year": float(test["lag_52"].iloc[0]),
            "linear_regression": float(lin.predict(test[LINEAR_FEATURES])[0]),
            "random_forest": float(rf.predict(test[FOREST_FEATURES])[0]),
        })
    return pd.DataFrame(rows)


def summarise(pred: pd.DataFrame, variant: str) -> pd.DataFrame:
    y = pred["actual"].to_numpy()
    base_err = np.abs(y - pred["prev_week"].to_numpy())
    season = pred["week_start"].dt.month.isin([9, 10, 11]).to_numpy()
    out = []
    for m in MODELS:
        p = pred[m].to_numpy()
        err = np.abs(y - p)
        out.append({
            "variant": variant,
            "model": m,
            "n_weeks": len(y),
            "MAE": round(mae(y, p)),
            "RMSE": round(rmse(y, p)),
            "sMAPE_%": round(smape(y, p), 2),
            "MAE_vs_prev_week_%": round(
                (1 - mae(y, p) / mae(y, pred["prev_week"].to_numpy())) * 100, 1
            ),
            "weeks_better_than_prev_%": round(float(np.mean(err < base_err)) * 100, 1),
            "MAE_Sep-Nov": round(float(err[season].mean())) if season.any() else np.nan,
        })
    return pd.DataFrame(out)


def plot(pred: pd.DataFrame, variant: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(pred["week_start"], pred["actual"], color="black", linewidth=2, label="Actual")
    ax.plot(pred["week_start"], pred["prev_week"], alpha=0.4, label="Previous week")
    ax.plot(pred["week_start"], pred["same_week_last_year"], alpha=0.7,
            label="Same week last year")
    ax.plot(pred["week_start"], pred["linear_regression"], label="Linear regression")
    ax.plot(pred["week_start"], pred["random_forest"], label="Random forest")
    ax.set_title(f"Walk-forward weekly demand forecasts - target variant: {variant}")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Units")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    out = REPORTS / f"forecast_{variant}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved {out.relative_to(ROOT)}")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    all_preds, all_summary = {}, []

    for v in VARIANTS:
        path = PROC / f"ml_{v}.csv"
        df = pd.read_csv(path, parse_dates=["week_start"])
        pred = walk_forward(df)
        assert pred["same_week_last_year"].notna().all(), "lag_52 missing for a test week"
        all_preds[v] = pred
        all_summary.append(summarise(pred, v))
        print(f"\nVariant '{v}': {len(pred)} test weeks "
              f"({pred['week_start'].min():%Y-%m-%d} -> {pred['week_start'].max():%Y-%m-%d}), "
              f"training rows {pred['train_rows'].min()} -> {pred['train_rows'].max()}")
        plot(pred, v)

    # fairness check: do all variants have the same test targets?
    ref = all_preds["all"]["actual"].to_numpy()
    same = all(np.allclose(ref, all_preds[v]["actual"].to_numpy()) for v in VARIANTS)
    print("\nTest targets identical across variants:", same)
    if not same:
        print("WARNING: variants are scored on different actual values; "
              "compare their metrics with care.")

    summary = pd.concat(all_summary, ignore_index=True)
    summary.to_csv(REPORTS / "forecast_evaluation.csv", index=False)
    long = pd.concat(
        [pred.assign(variant=variant) for variant, pred in all_preds.items()],
        ignore_index=True,
    )
    long.to_csv(REPORTS / "forecast_predictions.csv", index=False)

    pd.set_option("display.width", 200)
    for v in VARIANTS:
        print(f"\n===== RESULTS - variant '{v}' =====")
        print(summary[summary["variant"] == v].drop(columns="variant").to_string(index=False))
    print("\nLower MAE/RMSE/sMAPE is better. Positive MAE_vs_prev_week_% means the model "
          "beat the previous-week baseline.")
    print("Saved reports/forecast_evaluation.csv and reports/forecast_predictions.csv")


if __name__ == "__main__":
    main()