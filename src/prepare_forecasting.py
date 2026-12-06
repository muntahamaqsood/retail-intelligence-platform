r"""
Prepare weekly forecasting datasets from the DuckDB warehouse (read-only).

Save as  src/prepare_forecasting.py  and run:
    .\.venv\Scripts\python.exe src\prepare_forecasting.py

Optional but recommended:  .\.venv\Scripts\python.exe -m pip install holidays

Outputs in data/processed/:
  weekly_series.csv   full weekly calendar, all target variants, flags, observed days
  ml_all.csv          model-ready rows, all demand-target invoices
  ml_adjusted.csv     same, excluding flagged extreme orders
  ml_excl_dup.csv     same, excluding only the suspected duplicate invoice(s)

Feature construction
  * The lag and rolling columns use earlier sales only. I shift the series
    before calculating each rolling average.
  * I inferred the usual trading weekdays from sales across the full dataset,
    including the evaluation period. Expected trading days also account for
    UK bank holidays, so the weekday schedule includes information from the
    evaluation period.
  * I save observed trading days in weekly_series.csv for review. The models
    do not use that observed count as an input.
"""
from datetime import timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"
OUT = ROOT / "data" / "processed"

# Provisional, documented choices (change here, nothing else needs editing)
SHARE_THRESHOLD = 0.25          # invoice >= 25% of its week's demand ...
MIN_EXTREME_UNITS = 10_000      # ... AND at least 10,000 units
SUSPECTED_DUPLICATES = ["524174"]   # later invoice of the identical 45-line pair
ROLL_WINDOW = 4

ML_COLUMNS = ["week_start", "target", "lag_1", "lag_2", "roll_mean_4", "lag_52",
              "has_lag_52", "iso_week", "month", "week_sin", "week_cos",
              "n_bank_holidays", "expected_trading_days"]


def load_inputs(con):
    weekly = con.execute("SELECT * FROM v_weekly_demand ORDER BY week_start").df()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    inv = con.execute("""
        SELECT invoice_no, ANY_VALUE(customer_id) AS customer_id,
               CAST(date_trunc('week', MIN(date_key)) AS DATE) AS week_start,
               SUM(quantity) AS units, COUNT(*) AS lines
        FROM fact_sales WHERE in_demand_target GROUP BY invoice_no""").df()
    inv["week_start"] = pd.to_datetime(inv["week_start"])
    dow = con.execute("""
        SELECT isodow(date_key) AS dow,
               COUNT(DISTINCT CAST(date_trunc('week', date_key) AS DATE)) AS weeks_with_sales
        FROM fact_sales WHERE in_demand_target GROUP BY 1 ORDER BY 1""").df()
    return weekly, inv, dow


def flag_extreme(inv: pd.DataFrame) -> pd.DataFrame:
    inv = inv.copy()
    inv["week_total"] = inv.groupby("week_start")["units"].transform("sum")
    inv["share_of_week"] = inv["units"] / inv["week_total"]
    inv["is_extreme"] = (inv["share_of_week"] >= SHARE_THRESHOLD) & (inv["units"] >= MIN_EXTREME_UNITS)
    return inv


def units_removed_by_week(con, invoices) -> pd.Series:
    invoices = [str(i) for i in invoices]
    if not invoices:
        return pd.Series(dtype=float)
    in_list = ",".join("'" + i.replace("'", "''") + "'" for i in invoices)
    df = con.execute(f"""
        SELECT CAST(date_trunc('week', date_key) AS DATE) AS week_start, SUM(quantity) AS units
        FROM fact_sales WHERE in_demand_target AND invoice_no IN ({in_list}) GROUP BY 1""").df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df.set_index("week_start")["units"]


def planned_calendar(week_starts, trading_dows) -> pd.DataFrame:
    bank = {}
    try:
        import holidays
        years = range(week_starts.min().year, week_starts.max().year + 2)
        for subdiv in ("ENG", "England", None):
            try:
                bank = holidays.country_holidays("GB", subdiv=subdiv, years=years) \
                    if subdiv else holidays.country_holidays("GB", years=years)
                break
            except Exception:
                continue
    except ImportError:
        print("WARNING: 'holidays' package not installed; bank-holiday features set to 0.\n"
              "         Install with: .\\.venv\\Scripts\\python.exe -m pip install holidays")

    rows = []
    for ws in week_starts:
        days = [ws + timedelta(days=i) for i in range(7)]
        trading = [d for d in days if d.isoweekday() in trading_dows]
        n_bh = sum(1 for d in trading if d.date() in bank)
        iso_week = int(ws.isocalendar().week)
        rows.append({
            "week_start": ws,
            "iso_week": iso_week,
            "month": ws.month,
            "week_sin": np.sin(2 * np.pi * iso_week / 52),
            "week_cos": np.cos(2 * np.pi * iso_week / 52),
            "n_bank_holidays": n_bh,
            "expected_trading_days": len(trading) - n_bh,
        })
    return pd.DataFrame(rows)


def build_features(weekly: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = weekly.copy()
    df["target"] = df[target_col]
    s = df["target"]
    df["lag_1"] = s.shift(1)
    df["lag_2"] = s.shift(2)
    df["roll_mean_4"] = s.shift(1).rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).mean()
    df["lag_52"] = s.shift(52)   # same calendar week last year (complete calendar => 52 rows)
    df["has_lag_52"] = df["lag_52"].notna()
    keep = (~df["is_missing_week"] & ~df["is_partial_last_week"] & df["target"].notna()
            & df["lag_1"].notna() & df["lag_2"].notna() & df["roll_mean_4"].notna())
    return df.loc[keep, ML_COLUMNS].reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    try:
        weekly, inv, dow = load_inputs(con)
        inv = flag_extreme(inv)
        extreme = inv[inv["is_extreme"]].sort_values("share_of_week", ascending=False)
        removed_ext = units_removed_by_week(con, extreme["invoice_no"])
        removed_dup = units_removed_by_week(con, SUSPECTED_DUPLICATES)
    finally:
        con.close()

    # the calendar must be complete and weekly for shift() to mean "previous week"
    assert (weekly["week_start"].diff().dropna() == pd.Timedelta(days=7)).all(), "calendar has gaps"

    weekly["demand_all"] = weekly["units"]
    weekly["extreme_units_removed"] = weekly["week_start"].map(removed_ext).fillna(0)
    weekly["dup_units_removed"] = weekly["week_start"].map(removed_dup).fillna(0)
    weekly["demand_adjusted"] = weekly["demand_all"] - weekly["extreme_units_removed"]
    weekly["demand_excl_dup"] = weekly["demand_all"] - weekly["dup_units_removed"]

    n_weeks = int((~weekly["is_missing_week"]).sum())
    trading_dows = set(dow.loc[dow["weeks_with_sales"] >= 0.5 * n_weeks, "dow"])
    names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    print("Trading weekdays inferred from the data: "
          + ", ".join(names[d] for d in sorted(trading_dows)))

    cal = planned_calendar(weekly["week_start"], trading_dows)
    weekly = weekly.merge(cal, on="week_start")

    print(f"\nExtreme-order rule: share >= {SHARE_THRESHOLD:.0%} AND units >= {MIN_EXTREME_UNITS:,}")
    print(f"Flagged invoices: {len(extreme)}")
    print(extreme[["invoice_no", "customer_id", "week_start", "units", "lines",
                   "share_of_week"]].assign(share_of_week=lambda d: (d["share_of_week"] * 100).round(1))
          .to_string(index=False))
    print(f"Suspected duplicate invoice(s) used for 'excl_dup': {SUSPECTED_DUPLICATES}")

    weekly.to_csv(OUT / "weekly_series.csv", index=False)

    print("\nModel-ready datasets:")
    for name, col in [("all", "demand_all"), ("adjusted", "demand_adjusted"),
                      ("excl_dup", "demand_excl_dup")]:
        ml = build_features(weekly, col)
        ml.to_csv(OUT / f"ml_{name}.csv", index=False)
        print(f"  ml_{name}.csv: {len(ml)} rows, {int(ml['has_lag_52'].sum())} with lag_52, "
              f"{ml['week_start'].min():%Y-%m-%d} -> {ml['week_start'].max():%Y-%m-%d}")

    print("\nWeeks most affected by removing extreme orders:")
    aff = weekly.loc[weekly["extreme_units_removed"] > 0,
                     ["week_start", "demand_all", "extreme_units_removed", "demand_adjusted"]]
    print(aff.sort_values("extreme_units_removed", ascending=False).head(10).to_string(index=False))

    if "observed_trading_days" in weekly.columns:
        chk = weekly[~weekly["is_missing_week"] & ~weekly["is_partial_last_week"]]
        mism = chk[chk["observed_trading_days"] != chk["expected_trading_days"]]
        print(f"\nPlanned vs observed trading days: {len(mism)} of {len(chk)} weeks differ "
              "(validation only; observed days are not a model feature)")
        print(mism[["week_start", "expected_trading_days", "observed_trading_days",
                    "n_bank_holidays"]].head(15).to_string(index=False))
    print(f"\nSaved files to {OUT}")


if __name__ == "__main__":
    main()
