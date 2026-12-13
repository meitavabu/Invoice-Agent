"""Deterministic synthetic dataset generator for purchase orders, receipts, and invoices.

Generates CSV files in ``data/generated/`` with stable IDs and integer minor-unit
prices (``unit_price`` in CSV maps to ``unit_price_minor`` in ``contracts.contract``).

Usage:
    uv run python -m data.generate --seed 42 --output data/generated
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

from contracts.contract import Invoice, PurchaseOrder, Receipt

DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "generated"

SUPPLIERS = (
    "Delta",
    "Alpha Logistics",
    "Beta Supplies",
    "Gamma Tech",
    "Omega Office",
    "Sigma Hardware",
)
ITEMS = ("SKU-A", "SKU-B", "SKU-C", "SKU-D", "SKU-E", "SKU-F")
BASE_PRICES_MINOR = (1000, 1500, 2250, 3400, 4800, 7500)

PO_FIELDS = ("po_id", "supplier", "item", "qty_ordered", "unit_price", "po_date")
GR_FIELDS = ("gr_id", "po_id", "item", "qty_received", "gr_date")
INV_FIELDS = ("inv_id", "po_id", "supplier", "item", "qty_billed", "unit_price", "inv_date")

# Documented named edge-case scenarios (all within INV-001..INV-030).
EDGE_CASE_DOCS: tuple[dict[str, str], ...] = (
    {
        "inv_id": "INV-001",
        "scenario": "matched_baseline",
        "details": "Clean match against PO-001 and GR-001 (qty=100, unit_price=1000 minor).",
    },
    {
        "inv_id": "INV-002",
        "scenario": "quantity_excess",
        "details": "Billed 100 units vs 80 received across GR-002 (PO-002 ordered 100).",
    },
    {
        "inv_id": "INV-003",
        "scenario": "quantity_excess + price_variance",
        "details": "Billed 100 vs 80 received and unit_price 1050 vs PO-003 1000 minor.",
    },
    {
        "inv_id": "INV-004",
        "scenario": "price_variance",
        "details": "Unit price 1021 vs PO-004 1000 minor (exceeds 2% tolerance).",
    },
    {
        "inv_id": "INV-005",
        "scenario": "duplicate_invoice",
        "details": "Duplicate of INV-006 (same supplier, PO-005, and total 100*1000).",
    },
    {
        "inv_id": "INV-006",
        "scenario": "duplicate_invoice",
        "details": "Duplicate of INV-005 (same supplier, PO-005, and total 100*1000).",
    },
    {
        "inv_id": "INV-007",
        "scenario": "missing_po",
        "details": "References PO-901 which is intentionally absent from purchase_orders.csv.",
    },
    {
        "inv_id": "INV-008",
        "scenario": "missing_gr",
        "details": "References PO-008 which has intentionally no rows in goods_receipts.csv.",
    },
    {
        "inv_id": "INV-009",
        "scenario": "item_mismatch",
        "details": "Invoice item SKU-B differs from PO-009 item SKU-A.",
    },
    {
        "inv_id": "INV-031",
        "scenario": "matched_2pct_boundary",
        "details": "Unit price 1020 vs PO-031 1000 minor (exact 2% boundary, matched).",
    },
    {
        "inv_id": "INV-032",
        "scenario": "matched_split_receipts",
        "details": "Billed 100 units matched against two partial receipts (60 + 40 = 100).",
    },
)


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    """Write rows to CSV with UTF-8 encoding and LF line endings for determinism."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _build_purchase_orders(rng: random.Random, count: int = 150) -> list[dict[str, object]]:
    """Create ``count`` deterministic purchase order records."""
    start_date = date(2026, 10, 1)
    orders: list[dict[str, object]] = []
    for idx in range(1, count + 1):
        po_id = f"PO-{idx:03d}"
        if idx <= 10 or idx in (31, 32):
            supplier = "Delta"
            item = "SKU-A"
            qty_ordered = 100
            unit_price = 1000
            po_date = date(2026, 11, 20)
        else:
            supplier = rng.choice(SUPPLIERS)
            item = rng.choice(ITEMS)
            qty_ordered = rng.randint(20, 200)
            unit_price = rng.choice(BASE_PRICES_MINOR)
            po_date = start_date + timedelta(days=rng.randint(0, 50))
        orders.append(
            {
                "po_id": po_id,
                "supplier": supplier,
                "item": item,
                "qty_ordered": qty_ordered,
                "unit_price": unit_price,
                "po_date": po_date.isoformat(),
            }
        )
    return orders


def generate_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
    po_count: int = 150,
    invoice_count: int = 120,
) -> dict[str, int]:
    """Generate purchase_orders.csv, goods_receipts.csv, and invoices.csv deterministically."""
    if po_count < 120 or invoice_count < 35:
        raise ValueError("po_count must be >= 120 and invoice_count must be >= 35")

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    purchase_orders = _build_purchase_orders(rng, count=po_count)
    po_by_id = {str(po["po_id"]): po for po in purchase_orders}

    # Plan which POs intentionally omit goods receipts (missing_gr) or have partial/split GRs.
    missing_gr_pos = {"PO-008", "PO-014", "PO-020", "PO-026"}
    partial_gr_pos = {"PO-002", "PO-003", "PO-011", "PO-015", "PO-019", "PO-024", "PO-028"}
    split_gr_pos = {"PO-032", "PO-035", "PO-040", "PO-045", "PO-050"}

    receipts: list[dict[str, object]] = []
    gr_seq = 1
    for po in purchase_orders:
        po_id = str(po["po_id"])
        if po_id in missing_gr_pos:
            continue
        po_date = date.fromisoformat(str(po["po_date"]))
        qty_ordered = int(po["qty_ordered"])

        if po_id in partial_gr_pos:
            qty_rec = max(1, int(qty_ordered * 0.8))
            receipts.append(
                {
                    "gr_id": f"GR-{gr_seq:03d}",
                    "po_id": po_id,
                    "item": po["item"],
                    "qty_received": qty_rec,
                    "gr_date": (po_date + timedelta(days=5)).isoformat(),
                }
            )
            gr_seq += 1
        elif po_id in split_gr_pos:
            first = qty_ordered * 60 // 100
            second = qty_ordered - first
            for offset, part in ((4, first), (7, second)):
                receipts.append(
                    {
                        "gr_id": f"GR-{gr_seq:03d}",
                        "po_id": po_id,
                        "item": po["item"],
                        "qty_received": part,
                        "gr_date": (po_date + timedelta(days=offset)).isoformat(),
                    }
                )
                gr_seq += 1
        else:
            receipts.append(
                {
                    "gr_id": f"GR-{gr_seq:03d}",
                    "po_id": po_id,
                    "item": po["item"],
                    "qty_received": qty_ordered,
                    "gr_date": (po_date + timedelta(days=rng.randint(2, 10))).isoformat(),
                }
            )
            gr_seq += 1

    # Build 120 invoices: INV-002..INV-030 (29) + INV-005/006 duplicate pair = 30 discrepant (25%).
    # Note: INV-001 is clean matched; INV-002..INV-030 are 29 invoices, plus let's make INV-030
    # discrepant and add one more or use INV-002..INV-031? Let's keep INV-001 clean and make
    # INV-002..INV-030 (29) + INV-060 (1) = 30, OR even cleaner: INV-002..INV-031? No, keep
    # INV-031/032 as documented matched boundary cases and make INV-060 a duplicate of INV-059?
    # Better: make INV-002..INV-030 (29) + INV-033 (1) -> 30 discrepant out of 120 (exact 25%).
    invoices: list[dict[str, object]] = []
    missing_po_map = {"INV-007": "PO-901", "INV-013": "PO-902", "INV-021": "PO-903", "INV-029": "PO-904"}
    dup_pair_map = {
        "INV-005": "PO-005",
        "INV-006": "PO-005",
        "INV-016": "PO-016",
        "INV-017": "PO-016",
        "INV-022": "PO-022",
        "INV-023": "PO-022",
    }
    missing_gr_inv_map = {"INV-008": "PO-008", "INV-014": "PO-014", "INV-020": "PO-020", "INV-026": "PO-026"}
    item_mismatch_invs = {"INV-009", "INV-018", "INV-025"}
    multi_gap_invs = {"INV-003", "INV-015", "INV-024"}
    qty_excess_only_invs = {"INV-002", "INV-011", "INV-019", "INV-028"}
    price_var_only_invs = {"INV-004", "INV-010", "INV-012", "INV-027", "INV-030", "INV-033"}

    for idx in range(1, invoice_count + 1):
        inv_id = f"INV-{idx:03d}"
        if inv_id in missing_po_map:
            po_id = missing_po_map[inv_id]
            supplier = "Delta"
            item = "SKU-A"
            qty_billed = 50
            unit_price = 1000
            inv_date = date(2026, 12, 1)
            invoices.append(
                {
                    "inv_id": inv_id,
                    "po_id": po_id,
                    "supplier": supplier,
                    "item": item,
                    "qty_billed": qty_billed,
                    "unit_price": unit_price,
                    "inv_date": inv_date.isoformat(),
                }
            )
            continue

        if inv_id in dup_pair_map:
            po_id = dup_pair_map[inv_id]
        elif inv_id in missing_gr_inv_map:
            po_id = missing_gr_inv_map[inv_id]
        else:
            po_id = f"PO-{idx:03d}"

        po = po_by_id[po_id]
        supplier = str(po["supplier"])
        item = str(po["item"])
        qty_billed = int(po["qty_ordered"])
        unit_price = int(po["unit_price"])
        inv_date = date.fromisoformat(str(po["po_date"])) + timedelta(days=11)

        if inv_id == "INV-003":
            unit_price = 1050
        elif inv_id == "INV-004":
            unit_price = 1021
        elif inv_id == "INV-031":
            unit_price = 1020  # exact 2% tolerance -> matched
        elif inv_id in multi_gap_invs:
            unit_price = int(unit_price * 1.05)
        elif inv_id in price_var_only_invs:
            # Alternate positive and negative price variances beyond 2%.
            factor = 1.06 if idx % 2 == 0 else 0.94
            unit_price = int(round(unit_price * factor))
        elif inv_id in item_mismatch_invs:
            item = "SKU-B" if item != "SKU-B" else "SKU-C"
        elif inv_id in qty_excess_only_invs:
            pass  # PO already has partial GR (80%), so billing qty_ordered creates quantity_excess

        invoices.append(
            {
                "inv_id": inv_id,
                "po_id": po_id,
                "supplier": supplier,
                "item": item,
                "qty_billed": qty_billed,
                "unit_price": unit_price,
                "inv_date": inv_date.isoformat(),
            }
        )

    _write_csv(output_dir / "purchase_orders.csv", PO_FIELDS, purchase_orders)
    _write_csv(output_dir / "goods_receipts.csv", GR_FIELDS, receipts)
    _write_csv(output_dir / "invoices.csv", INV_FIELDS, invoices)

    return {
        "purchase_orders": len(purchase_orders),
        "goods_receipts": len(receipts),
        "invoices": len(invoices),
    }


def load_dataset(
    data_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[PurchaseOrder], list[Receipt], list[Invoice]]:
    """Load generated CSVs and map columns (including unit_price -> unit_price_minor) to DTOs."""
    with (data_dir / "purchase_orders.csv").open("r", encoding="utf-8", newline="") as handle:
        pos = [
            PurchaseOrder(
                doc_type="po",
                po_id=row["po_id"],
                supplier=row["supplier"],
                item=row["item"],
                qty_ordered=int(row["qty_ordered"]),
                unit_price_minor=int(row["unit_price"]),
                po_date=date.fromisoformat(row["po_date"]),
            )
            for row in csv.DictReader(handle)
        ]

    with (data_dir / "goods_receipts.csv").open("r", encoding="utf-8", newline="") as handle:
        grs = [
            Receipt(
                doc_type="gr",
                gr_id=row["gr_id"],
                po_id=row["po_id"],
                item=row["item"],
                qty_received=int(row["qty_received"]),
                gr_date=date.fromisoformat(row["gr_date"]),
            )
            for row in csv.DictReader(handle)
        ]

    with (data_dir / "invoices.csv").open("r", encoding="utf-8", newline="") as handle:
        invs = [
            Invoice(
                doc_type="invoice",
                inv_id=row["inv_id"],
                po_id=row["po_id"],
                supplier=row["supplier"],
                item=row["item"],
                qty_billed=int(row["qty_billed"]),
                unit_price_minor=int(row["unit_price"]),
                inv_date=date.fromisoformat(row["inv_date"]),
            )
            for row in csv.DictReader(handle)
        ]

    return pos, grs, invs


def main() -> None:
    """CLI entry point for generating synthetic invoice-matching CSVs."""
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic invoice data.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed (default: 42)")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated CSV files",
    )
    args = parser.parse_args()
    counts = generate_dataset(output_dir=args.output, seed=args.seed)
    print(
        f"Generated dataset (seed={args.seed}) in {args.output}: "
        f"{counts['purchase_orders']} POs, {counts['goods_receipts']} GRs, {counts['invoices']} invoices."
    )


if __name__ == "__main__":
    main()
