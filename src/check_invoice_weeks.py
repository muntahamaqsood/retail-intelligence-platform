r"""
Check whether any demand-target invoice has lines in more than one calendar week.

Save as  src/check_invoice_weeks.py  and run from the project root:
    .\.venv\Scripts\python.exe src\check_invoice_weeks.py

Why: prepare_forecasting.py assigns each invoice to the week of its earliest line when
it computes the "share of the week" for the extreme-order rule. That is exact only if
invoices do not span weeks. Read-only; the warehouse is not modified.
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"

# The seven invoices flagged by the project's rule (25% of the week AND >= 10,000 units)
FLAGGED = ["518505", "497946", "495194", "501534", "524174", "502269", "493819"]

SPAN_SQL = """
    SELECT invoice_no, COUNT(DISTINCT CAST(date_trunc('week', date_key) AS DATE)) AS weeks,
           MIN(date_key) AS first_day, MAX(date_key) AS last_day,
           COUNT(*) AS line_count, SUM(quantity) AS units
    FROM fact_sales WHERE in_demand_target
    GROUP BY invoice_no
    HAVING COUNT(DISTINCT CAST(date_trunc('week', date_key) AS DATE)) > 1
"""


def main() -> None:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        total = con.execute(
            "SELECT COUNT(DISTINCT invoice_no) FROM fact_sales WHERE in_demand_target"
        ).fetchone()[0]
        spanning = con.execute(SPAN_SQL + " ORDER BY units DESC").df()

        print(f"Invoices in the demand target: {total:,}")
        print(f"Invoices with lines in more than one calendar week: {len(spanning):,}")
        if len(spanning):
            print(f"Units on those invoices: {int(spanning['units'].sum()):,}")
            print("\nLargest 15 such invoices:")
            print(spanning.head(15).to_string(index=False))

        hit = spanning[spanning["invoice_no"].isin(FLAGGED)]
        print(f"\nOf the {len(FLAGGED)} flagged extreme invoices, "
              f"{len(hit)} span more than one week.")
        if len(hit):
            print(hit.to_string(index=False))
        print("\nIf the count is 0 (or the affected invoices are tiny), the invoice-share "
              "calculation in prepare_forecasting.py is unaffected.")
    finally:
        con.close()


if __name__ == "__main__":
    main()
