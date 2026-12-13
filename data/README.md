# Synthetic Dataset Generation

## Command and Seed

Run from the repository root:

```sh
uv run python -m data.generate --seed 42 --output data/generated
```

Default seed: `42`. Running with the same seed produces byte-for-byte identical CSV files in `data/generated/`:
- `purchase_orders.csv` (150 rows)
- `goods_receipts.csv` (151 rows, including split receipts and intentional omissions)
- `invoices.csv` (120 rows, with 30 discrepant invoices = 25%)

## Column Mapping & Money Units

All monetary values are stored as integer minor units (ILS agorot: `1050` = `10.50` ILS).

| CSV File | CSV Column | Contract DTO / Field | Notes |
|---|---|---|---|
| `purchase_orders.csv` | `po_id`, `supplier`, `item`, `qty_ordered`, `po_date` | `PurchaseOrder` matching fields | `doc_type="po"` added on load |
| `purchase_orders.csv` | `unit_price` | `PurchaseOrder.unit_price_minor` | Integer minor units (agorot) |
| `goods_receipts.csv` | `gr_id`, `po_id`, `item`, `qty_received`, `gr_date` | `Receipt` matching fields | `doc_type="gr"` added on load |
| `invoices.csv` | `inv_id`, `po_id`, `supplier`, `item`, `qty_billed`, `inv_date` | `Invoice` matching fields | `doc_type="invoice"` added on load |
| `invoices.csv` | `unit_price` | `Invoice.unit_price_minor` | Integer minor units (agorot) |

## Edge-Case Reference Table

| Invoice ID | Scenario | Details |
|---|---|---|
| `INV-001` | `matched_baseline` | Clean match against `PO-001` and `GR-001` (`qty=100`, `unit_price=1000`). |
| `INV-002` | `quantity_excess` | Billed `100` vs received `80` (`PO-002`, `GR-002`). |
| `INV-003` | `quantity_excess` + `price_variance` | Billed `100` vs `80` received; `unit_price=1050` vs `PO-003` `1000`. |
| `INV-004` | `price_variance` | `unit_price=1021` vs `PO-004` `1000` (exceeds 2% tolerance). |
| `INV-005`, `INV-006` | `duplicate_invoice` | Same supplier, `PO-005`, and total (`100 * 1000`). |
| `INV-007` | `missing_po` | References `PO-901` (intentionally absent from `purchase_orders.csv`). |
| `INV-008` | `missing_gr` | References `PO-008` (intentionally has no rows in `goods_receipts.csv`). |
| `INV-009` | `item_mismatch` | Invoice item `SKU-B` differs from `PO-009` item `SKU-A`. |
| `INV-031` | `matched_2pct_boundary` | `unit_price=1020` vs `PO-031` `1000` (exact 2% boundary, matched). |
| `INV-032` | `matched_split_receipts` | Billed `100` matched against two partial receipts (`60 + 40 = 100`). |
