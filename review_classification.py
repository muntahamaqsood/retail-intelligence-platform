
"""
DAY 3 - Retail Intelligence Platform
Transaction Classification Review

Purpose:
1. Review unusual stock codes.
2. Compare old and new valid-sale rules.
3. Investigate unusually large transactions.
4. Create a complete weekly calendar.
5. Save reports for further analysis.

Input:
    data/interim/transactions_flagged.csv

Outputs:
    reports/stockcode_review.csv
    reports/largest_transactions.csv
    data/interim/weekly_calendar.csv

Original dataset is never modified.
"""

from pathlib import Path
import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

SOURCE = Path("data/interim/transactions_flagged.csv")
INTERIM = Path("data/interim")
REPORTS = Path("reports")

INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CANDIDATE ADMINISTRATIVE STOCK CODES
# ==========================================

# These are provisional classifications.
# We will review them using actual descriptions.

ADMIN_CODES = {
    "POST",
    "D",
    "M",
    "BANK CHARGES",
    "AMAZONFEE",
    "DOT",
    "CRUK",
    "S",
    "B",
    "ADJUST",
    "ADJUST2",
    "C2",
    "PADS"
}

ADMIN_PREFIXES = (
    "GIFT_",
    "TEST"
)


def is_admin(code):
    """Identify candidate non-merchandise stock codes."""

    if pd.isna(code):
        return False

    code = str(code).strip().upper()

    return (
        code in ADMIN_CODES
        or code.startswith(ADMIN_PREFIXES)
    )


# ==========================================
# 3. LOAD FLAGGED TRANSACTIONS
# ==========================================

def load_data():

    print("\nLoading flagged transactions...")

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Missing file: {SOURCE}\n"
            "Please run check_forecasting.py first."
        )

    df = pd.read_csv(
        SOURCE,
        parse_dates=["InvoiceDate"],
        dtype={
            "Invoice": "string",
            "StockCode": "string"
        },
        low_memory=False
    )

    # Ensure boolean flags are actual booleans.
    flag_columns = [
        "is_cancellation",
        "is_nonpositive_qty",
        "is_nonpositive_price",
        "is_non_product",
        "is_missing_customer",
        "is_valid_sale"
    ]

    for column in flag_columns:
        if column in df.columns:
            if df[column].dtype != bool:
                df[column] = (
                    df[column]
                    .astype("string")
                    .str.lower()
                    .map({"true": True, "false": False})
                )

    print(f"Loaded {len(df):,} records")

    return df


# ==========================================
# 4. REVIEW UNUSUAL STOCK CODES
# ==========================================

def review_stock_codes(df):

    print("\n========== STOCK CODE REVIEW ==========")

    df = df.copy()

    df["is_admin_code"] = (
        df["StockCode"].map(is_admin)
    )

    # Existing five-digit rule from Day 2.
    # This is only used for comparison.
    unusual = df[
        ~df["StockCode"].str.match(
            r"^\d{5}", na=False
        )
    ].copy()

    review = (
        unusual.groupby("StockCode", dropna=False)
        .agg(
            rows=("Invoice", "size"),
            units=("Quantity", "sum"),
            example_description=("Description", "first"),
            treated_as_admin=("is_admin_code", "first")
        )
        .sort_values("rows", ascending=False)
    )

    output = REPORTS / "stockcode_review.csv"

    review.to_csv(output)

    print("\nTop 40 unusual stock codes:")
    print(review.head(40).to_string())

    print(
        "\nTotal distinct unusual codes:",
        len(review)
    )

    possible_products = review[
        ~review["treated_as_admin"]
    ]

    print("\nPossible merchandise previously excluded:")
    print(possible_products.head(30).to_string())

    print("\nSaved:", output)

    return df


# ==========================================
# 5. COMPARE VALID-SALE RULES
# ==========================================

def compare_classification(df):

    print("\n========== CLASSIFICATION COMPARISON ==========")

    # Old rule excluded all codes not beginning
    # with five digits.
    old_valid = df["is_valid_sale"].fillna(False)

    # Improved candidate rule:
    # Only explicitly classified admin codes
    # are excluded.
    new_valid = (
        ~df["is_cancellation"].fillna(False)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & ~df["is_admin_code"]
        & df["InvoiceDate"].notna()
    )

    df["is_valid_sale_v2"] = new_valid

    old_count = int(old_valid.sum())
    new_count = int(new_valid.sum())

    recovered = int(
        ((~old_valid) & new_valid).sum()
    )

    print(f"Old valid-sale rows: {old_count:,}")
    print(f"New valid-sale rows: {new_count:,}")
    print(f"Newly recovered rows: {recovered:,}")

    print(
        "\nNote: The new rule is provisional until "
        "we review the stock-code report."
    )

    return df


# ==========================================
# 6. INVESTIGATE LARGE TRANSACTIONS
# ==========================================

def review_large_transactions(df):

    print("\n========== LARGEST TRANSACTIONS ==========")

    df = df.copy()

    df["absolute_quantity"] = (
        df["Quantity"].abs()
    )

    columns = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID"
    ]

    largest = (
        df.nlargest(15, "absolute_quantity")[columns]
    )

    print("\nTop 15 by absolute quantity:")
    print(largest.to_string(index=False))

    output = REPORTS / "largest_transactions.csv"

    largest.to_csv(output, index=False)

    print("\nSaved:", output)


# ==========================================
# 7. CREATE WEEKLY CALENDAR
# ==========================================

def create_weekly_calendar(df):

    print("\n========== WEEKLY CALENDAR ==========")

    df = df.copy()

    df["week_start"] = (
        df["InvoiceDate"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    valid = df[df["is_valid_sale_v2"]]

    weekly = (
        valid.groupby("week_start")
        .agg(
            units=("Quantity", "sum"),
            invoices=("Invoice", "nunique")
        )
    )

    # Generate every calendar week, including
    # weeks with no recorded sales.
    full_calendar = pd.date_range(
        start=weekly.index.min(),
        end=weekly.index.max(),
        freq="W-MON"
    )

    weekly = weekly.reindex(full_calendar)

    weekly.index.name = "week_start"

    weekly["is_missing_week"] = (
        weekly["units"].isna()
    )

    # The dataset ends partway through its final
    # calendar week.
    last_timestamp = df["InvoiceDate"].max()

    last_week_start = (
        last_timestamp
        .to_period("W-SUN")
        .start_time
    )

    weekly["is_partial_last_week"] = (
        weekly.index == last_week_start
    )

    output = INTERIM / "weekly_calendar.csv"

    weekly.to_csv(output)

    print("Calendar weeks:", len(weekly))

    print(
        "Missing weeks:",
        int(weekly["is_missing_week"].sum())
    )

    print("\nWeeks without recorded valid sales:")

    print(
        weekly.loc[
            weekly["is_missing_week"]
        ].to_string()
    )

    print("\nLast transaction:", last_timestamp)
    print("Final week begins:", last_week_start)

    print("\nSaved:", output)

    return weekly


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 55)
    print("DAY 3 - TRANSACTION CLASSIFICATION REVIEW")
    print("=" * 55)

    df = load_data()

    df = review_stock_codes(df)

    df = compare_classification(df)

    review_large_transactions(df)

    create_weekly_calendar(df)

    print("\n" + "=" * 55)
    print("DAY 3 REVIEW COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("\nNext steps:")
    print("1. Review unusual stock codes.")
    print("2. Investigate large orders/cancellations.")
    print("3. Finalise transaction classification.")
    print("4. Build DuckDB star schema.")


if __name__ == "__main__":
    main()
