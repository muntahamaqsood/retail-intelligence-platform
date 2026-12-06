r"""
Inspect one invoice in the warehouse.

    .\.venv\Scripts\python.exe src\inspect_invoice.py 524174

Shows: the invoice's lines vs the typical order size of each product,
the customer's other purchases, and any later cancellations by that customer.
"""
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.duckdb"


def main() -> None:
    invoice = sys.argv[1] if len(sys.argv) > 1 else "524174"
    con = duckdb.connect(str(DB), read_only=True)
    try:
        head = con.execute("""
            SELECT invoice_no, customer_id, MIN(invoice_ts) AS ts, COUNT(*) AS lines,
                   SUM(quantity) AS units, ROUND(SUM(line_amount), 2) AS amount,
                   ANY_VALUE(country) AS country
            FROM fact_sales WHERE invoice_no = ? GROUP BY invoice_no, customer_id
        """, [invoice]).df()
        if head.empty:
            print(f"Invoice {invoice} not found.")
            return
        print("INVOICE SUMMARY")
        print(head.to_string(index=False))
        customer = int(head["customer_id"].iloc[0])
        ts = head["ts"].iloc[0]

        print("\nTOP 10 LINES vs TYPICAL ORDER SIZE OF THE SAME PRODUCT")
        print(con.execute("""
            SELECT f.stock_code, p.description, f.quantity, f.unit_price,
                   (SELECT median(g.quantity) FROM fact_sales g
                    WHERE g.stock_code = f.stock_code AND g.in_demand_target
                      AND g.invoice_no <> f.invoice_no) AS median_qty_other_orders
            FROM fact_sales f JOIN dim_product p USING (stock_code)
            WHERE f.invoice_no = ? ORDER BY f.quantity DESC LIMIT 10
        """, [invoice]).df().to_string(index=False))

        if customer == 0:
            print("\nCustomer is unknown/guest; no history available.")
            return

        print(f"\nCUSTOMER {customer}: invoice history (largest 15 by units)")
        print(con.execute("""
            SELECT invoice_no, MIN(date_key) AS date, COUNT(*) AS lines,
                   SUM(quantity) AS units, BOOL_OR(is_cancellation) AS is_cancel
            FROM fact_sales WHERE customer_id = ?
            GROUP BY invoice_no ORDER BY ABS(SUM(quantity)) DESC LIMIT 15
        """, [customer]).df().to_string(index=False))

        later = con.execute("""
            SELECT invoice_no, stock_code, quantity, invoice_ts FROM fact_sales
            WHERE customer_id = ? AND is_cancellation AND invoice_ts >= ?
            ORDER BY invoice_ts LIMIT 20
        """, [customer, ts]).df()
        print(f"\nCancellations by this customer after the invoice: {len(later)} shown (max 20)")
        if len(later):
            print(later.to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()
