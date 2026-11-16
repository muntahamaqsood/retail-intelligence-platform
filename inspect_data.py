
from pathlib import Path
import pandas as pd

# ==========================================
# DAY 1: ONLINE RETAIL II DATASET INSPECTION
# ==========================================

file_path = Path("data/raw/online_retail_II.xlsx")

if not file_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {file_path}"
    )

print("Starting Retail Intelligence dataset inspection...")

# Load both worksheets
sheets = pd.read_excel(file_path, sheet_name=None)

print(f"\nTotal worksheets: {len(sheets)}")

all_data = []

for sheet_name, df in sheets.items():

    print(f"\n{'=' * 45}")
    print(f"WORKSHEET: {sheet_name}")
    print(f"{'=' * 45}")

    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Column names:", df.columns.tolist())

    # Convert invoice dates
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    print("\nDate range:")
    print("Start:", df["InvoiceDate"].min())
    print("End:", df["InvoiceDate"].max())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Identify cancelled invoices
    cancelled = (
        df["Invoice"]
        .astype("string")
        .str.startswith("C", na=False)
    )

    print("\nCancelled transaction rows:", cancelled.sum())
    print(
        "Unique cancelled invoices:",
        df.loc[cancelled, "Invoice"].nunique()
    )

    # Check quantities and prices
    print("\nQuantity <= 0:",
          (df["Quantity"] <= 0).sum())

    print("Price <= 0:",
          (df["Price"] <= 0).sum())

    # Product information
    print("\nUnique products:",
          df["StockCode"].nunique())

    print("Unique customers:",
          df["Customer ID"].nunique())

    # Count weeks with transactions
    print(
        "Weeks with records:",
        df["InvoiceDate"].dt.to_period("W").nunique()
    )

    # Duplicate rows
    print("\nExact duplicate rows:", df.duplicated().sum())

    # Keep data for overall summary
    all_data.append(df)

# ==========================================
# OVERALL DATASET SUMMARY
# ==========================================

combined = pd.concat(all_data, ignore_index=True)

print(f"\n{'=' * 45}")
print("OVERALL DATASET SUMMARY")
print(f"{'=' * 45}")

print("Total records:", len(combined))
print("Total unique products:", combined["StockCode"].nunique())
print("Total unique customers:", combined["Customer ID"].nunique())

print("Overall start date:", combined["InvoiceDate"].min())
print("Overall end date:", combined["InvoiceDate"].max())

print(
    "Total weeks:",
    combined["InvoiceDate"].dt.to_period("W").nunique()
)

print("\nDataset inspection completed successfully!")
