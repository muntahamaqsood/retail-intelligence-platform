r"""Repeated-invoice check (read-only).

Save as src/check_repeated_invoices.py and run:
    .\.venv\Scripts\python.exe src\check_repeated_invoices.py 518505 524174

Compares invoice lines and identifies repeated large-invoice summary signatures.
Identical signatures are candidates for investigation, not proof of duplication.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"
MIN_UNITS = 1000


def invoice_lines(con, invoice: str) -> pd.DataFrame:
    d = con.execute(
        "SELECT stock_code, quantity, unit_price FROM fact_sales WHERE invoice_no = ?",
        [invoice],
    ).df()
    d["occ"] = d.groupby(["stock_code", "quantity", "unit_price"], dropna=False).cumcount()
    return d


def compare(con, a: str, b: str) -> None:
    print(f"PART 1 - COMPARING INVOICES {a} AND {b}")
    print(con.execute("""
        SELECT invoice_no, ANY_VALUE(customer_id) AS customer_id,
               MIN(invoice_ts) AS ts, COUNT(*) AS lines,
               SUM(quantity) AS units, ROUND(SUM(line_amount), 2) AS amount
        FROM fact_sales WHERE invoice_no IN (?, ?)
        GROUP BY invoice_no ORDER BY ts
    """, [a, b]).df().to_string(index=False))

    da, db = invoice_lines(con, a), invoice_lines(con, b)
    if da.empty or db.empty:
        print("One of the invoices was not found.")
        return
    m = da.merge(db, on=["stock_code", "quantity", "unit_price", "occ"],
                 how="outer", indicator=True)
    counts = m["_merge"].astype(str).value_counts().to_dict()
    print(f"\nLines in {a}: {len(da)}   lines in {b}: {len(db)}")
    print(f"Identical lines (same product, quantity and price): {counts.get('both', 0)}")
    print(f"Only in {a}: {counts.get('left_only', 0)}   only in {b}: {counts.get('right_only', 0)}")
    print(f"Products in common: {len(set(da['stock_code']) & set(db['stock_code']))}")
    print("Identical lines raise suspicion of a copied invoice, but are not conclusive proof.")


def repeated_signatures(con) -> None:
    print(f"\nPART 2 - INVOICES >= {MIN_UNITS:,} UNITS WITH AN IDENTICAL SIGNATURE")
    out = con.execute("""
        WITH inv AS (
            SELECT invoice_no, ANY_VALUE(customer_id) AS customer_id,
                   MIN(invoice_ts) AS ts, COUNT(*) AS lines,
                   SUM(quantity) AS units, ROUND(SUM(line_amount), 2) AS amount
            FROM fact_sales WHERE in_demand_target GROUP BY invoice_no
        )
        SELECT units, lines, amount, COUNT(*) AS invoices,
               STRING_AGG(invoice_no, ', ' ORDER BY ts) AS invoice_list,
               STRING_AGG(CAST(customer_id AS VARCHAR), ', ' ORDER BY ts) AS customers
        FROM inv WHERE units >= ?
        GROUP BY units, lines, amount HAVING COUNT(*) > 1
        ORDER BY units DESC LIMIT 20
    """, [MIN_UNITS]).df()
    if out.empty:
        print("No repeated signatures found.")
    else:
        print(out.to_string(index=False))
        print("\nRepeated signatures warrant line-by-line review; they do not prove duplication.")


def main() -> None:
    a = sys.argv[1] if len(sys.argv) > 1 else "518505"
    b = sys.argv[2] if len(sys.argv) > 2 else "524174"
    con = duckdb.connect(str(DB), read_only=True)
    try:
        compare(con, a, b)
        repeated_signatures(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
