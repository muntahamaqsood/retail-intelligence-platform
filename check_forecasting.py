
"""
Retail Intelligence Platform
Forecasting feasibility and data-quality analysis.

This script:
1. Reads both Online Retail II worksheets.
2. Identifies repeated records across worksheets.
3. Flags cancellations, invalid values and non-product codes.
4. Calculates weekly sales and return statistics.
5. Saves CSV files and a forecasting feasibility chart.

The original Excel workbook is never modified.
"""

from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------
# 1. Project paths
# ---------------------------------------

RAW = Path("data/raw/online_retail_II.xlsx")
INTERIM = Path("data/interim")
REPORTS = Path("reports")

INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "Invoice", "StockCode", "Description",
    "Quantity", "InvoiceDate", "Price",
    "Customer ID", "Country"
]


# ---------------------------------------
# 2. Load both worksheets
# ---------------------------------------

def load_data():
    print("\nLoading Online Retail II dataset...")

    sheets = pd.read_excel(RAW, sheet_name=None)
    frames = []

    for sheet_number, (name, df) in enumerate(sheets.items()):
        df = df.copy()

        df["InvoiceDate"] = pd.to_datetime(
            df["InvoiceDate"], errors="coerce"
        )

        df["sheet_no"] = sheet_number
        df["sheet_name"] = name
        df["source_row"] = range(2, len(df) + 2)

        frames.append(df)

        print(f"{name}: {len(df):,} rows")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------
# 3. Detect cross-sheet duplicates
# ---------------------------------------

def check_cross_sheet_duplicates(df):
    print("\nChecking cross-sheet duplicates...")

    first = df[df["sheet_no"] == 0].copy()
    second = df[df["sheet_no"] == 1].copy()

    overlap_start = second["InvoiceDate"].min()
    overlap_end = first["InvoiceDate"].max()

    print("Overlap:", overlap_start, "to", overlap_end)

    first_overlap = first[
        first["InvoiceDate"] >= overlap_start
    ].copy()

    second_overlap = second[
        second["InvoiceDate"] <= overlap_end
    ].copy()

    print("First-sheet overlap rows:", len(first_overlap))
    print("Second-sheet overlap rows:", len(second_overlap))

    # Match repeated occurrences one by one.
    for part in (first_overlap, second_overlap):
        part["_occurrence"] = (
            part.groupby(COLUMNS, dropna=False).cumcount()
        )

    first_keys = first_overlap[
        COLUMNS + ["_occurrence"]
    ].copy()

    first_keys["_found_in_first"] = True

    matched = second_overlap.merge(
        first_keys,
        on=COLUMNS + ["_occurrence"],
        how="left",
        validate="one_to_one"
    )

    duplicate_rows = matched[
        matched["_found_in_first"].eq(True)
    ]

    print(
        "Repeated rows across worksheets:",
        f"{len(duplicate_rows):,}"
    )

    # Keep an audit of excluded rows.
    duplicate_rows[
        ["sheet_name", "source_row"] + COLUMNS
    ].to_csv(
        REPORTS / "cross_sheet_duplicates.csv",
        index=False
    )

    # Remove only matched second-sheet occurrences.
    # Original Excel file remains unchanged.
    drop_indices = duplicate_rows.index

    # Merge may reset the index, so use source row identity.
    excluded_source_rows = set(
        duplicate_rows["source_row"].tolist()
    )

    excluded_mask = (
        (df["sheet_no"] == 1)
        & df["source_row"].isin(excluded_source_rows)
    )

    cleaned = df.loc[~excluded_mask].copy()

    print("Rows before:", f"{len(df):,}")
    print("Rows after:", f"{len(cleaned):,}")

    return cleaned


# ---------------------------------------
# 4. Add data-quality flags
# ---------------------------------------

def add_quality_flags(df):
    print("\nChecking data quality...")

    df = df.copy()

    df["Invoice"] = df["Invoice"].astype("string")
    df["StockCode"] = df["StockCode"].astype("string")

    df["is_cancellation"] = (
        df["Invoice"].str.startswith("C", na=False)
    )

    df["is_nonpositive_qty"] = df["Quantity"] <= 0
    df["is_nonpositive_price"] = df["Price"] <= 0

    # This initial rule flags stock codes that do not start with five digits.
    # review_classification.py compares it with the warehouse rule.
    df["is_non_product"] = ~df[
        "StockCode"
    ].str.match(r"^\d{5}", na=False)

    df["is_missing_customer"] = (
        df["Customer ID"].isna()
    )

    df["is_valid_sale"] = (
        ~df["is_cancellation"]
        & ~df["is_nonpositive_qty"]
        & ~df["is_nonpositive_price"]
        & ~df["is_non_product"]
        & df["InvoiceDate"].notna()
    )

    flags = [
        "is_cancellation",
        "is_nonpositive_qty",
        "is_nonpositive_price",
        "is_non_product",
        "is_missing_customer",
        "is_valid_sale"
    ]

    print("\nFlag counts (categories can overlap):")

    for flag in flags:
        print(f"{flag}: {int(df[flag].sum()):,}")

    print("\nTop excluded stock codes:")
    print(
        df.loc[df["is_non_product"], "StockCode"]
        .value_counts()
        .head(15)
        .to_string()
    )

    return df


# ---------------------------------------
# 5. Build weekly sales series
# ---------------------------------------

def create_weekly_series(df):
    print("\nBuilding weekly sales series...")

    df = df.copy()

    df["week_start"] = (
        df["InvoiceDate"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    df["day"] = df["InvoiceDate"].dt.normalize()
    df["revenue"] = df["Quantity"] * df["Price"]

    valid = df[df["is_valid_sale"]]

    weekly = valid.groupby("week_start").agg(
        units=("Quantity", "sum"),
        revenue=("revenue", "sum"),
        invoices=("Invoice", "nunique"),
        transaction_lines=("Invoice", "size"),
        trading_days=("day", "nunique")
    )

    # Negative cancellation quantities give an
    # approximate net-units view, not a fully
    # reconciled return ledger.
    returns = df[
        df["is_cancellation"]
        & ~df["is_non_product"]
        & (df["Quantity"] < 0)
    ].groupby("week_start")["Quantity"].sum()

    weekly["returned_units"] = (
        returns.reindex(weekly.index).fillna(0)
    )

    weekly["net_units"] = (
        weekly["units"] + weekly["returned_units"]
    )

    return weekly.sort_index()


# ---------------------------------------
# 6. Report forecasting feasibility
# ---------------------------------------

def report_weekly(weekly):
    print("\n========== WEEKLY ANALYSIS ==========")

    print("Weeks with valid sales:", len(weekly))

    print("\nFirst 3 weeks:")
    print(weekly.head(3).to_string())

    print("\nLast 3 weeks:")
    print(weekly.tail(3).to_string())

    sparse = weekly[weekly["trading_days"] < 5]

    print("\nWeeks with fewer than 5 trading days:")
    print(sparse.to_string())

    print("\nWeekly units statistics:")
    print(weekly["units"].describe().to_string())

    print("\nLowest 5 weeks:")
    print(weekly["units"].nsmallest(5).to_string())

    print("\nHighest 5 weeks:")
    print(weekly["units"].nlargest(5).to_string())

    print("\nFirst week:", weekly.index.min())
    print("Last week:", weekly.index.max())

    # Check calendar gaps.
    expected_weeks = pd.date_range(
        weekly.index.min(),
        weekly.index.max(),
        freq="W-MON"
    )

    missing_weeks = expected_weeks.difference(weekly.index)

    print("\nCalendar weeks without valid sales:",
          len(missing_weeks))

    if len(missing_weeks):
        print(missing_weeks)


# ---------------------------------------
# 7. Create chart
# ---------------------------------------

def create_chart(weekly):
    print("\nCreating chart...")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        weekly.index,
        weekly["units"],
        label="Valid sales units"
    )

    ax.plot(
        weekly.index,
        weekly["net_units"],
        label="Approximate net units",
        alpha=0.7
    )

    ax.set_title("Online Retail II - Weekly Unit Sales")
    ax.set_xlabel("Week")
    ax.set_ylabel("Units sold")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = REPORTS / "weekly_units.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print("Chart saved:", output)


# ---------------------------------------
# 8. Run everything
# ---------------------------------------

def main():
    if not RAW.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW}"
        )

    print("Starting forecasting feasibility and data-quality checks...")

    df = load_data()
    df = check_cross_sheet_duplicates(df)
    df = add_quality_flags(df)

    weekly = create_weekly_series(df)
    report_weekly(weekly)

    weekly.to_csv(
        INTERIM / "weekly_series.csv"
    )

    df.to_csv(
        INTERIM / "transactions_flagged.csv",
        index=False
    )

    create_chart(weekly)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
