"""Tests for deterministic synthetic dataset generation, mapping, and edge cases."""
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from data.generate import DEFAULT_OUTPUT_DIR, DEFAULT_SEED, generate_dataset, load_dataset


def _classify_invoice_gaps(pos, grs, invs) -> dict[str, list[str]]:
    """Compute expected gap kinds per invoice ID using contract matching rules."""
    po_by_id = {po.po_id: po for po in pos}
    grs_by_po: dict[str, list] = defaultdict(list)
    for gr in grs:
        grs_by_po[gr.po_id].append(gr)

    dup_groups: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for inv in invs:
        key = (inv.supplier.strip().casefold(), inv.po_id, inv.qty_billed * inv.unit_price_minor)
        dup_groups[key].append(inv.inv_id)

    gaps_by_inv: dict[str, list[str]] = {}
    for inv in invs:
        kinds: list[str] = []
        po = po_by_id.get(inv.po_id)
        if po is None:
            kinds.append("missing_po")
        else:
            if inv.item != po.item:
                kinds.append("item_mismatch")
            po_grs = grs_by_po.get(po.po_id, [])
            if not po_grs:
                kinds.append("missing_gr")
            else:
                total_received = sum(gr.qty_received for gr in po_grs)
                if inv.qty_billed > total_received:
                    kinds.append("quantity_excess")

            expected_price = po.unit_price_minor
            actual_price = inv.unit_price_minor
            if expected_price == 0:
                if actual_price != 0:
                    kinds.append("price_variance")
            elif 100 * abs(actual_price - expected_price) > 2 * expected_price:
                kinds.append("price_variance")

        dup_key = (inv.supplier.strip().casefold(), inv.po_id, inv.qty_billed * inv.unit_price_minor)
        if len(dup_groups[dup_key]) > 1:
            kinds.append("duplicate_invoice")

        gaps_by_inv[inv.inv_id] = kinds
    return gaps_by_inv


class DatasetTests(unittest.TestCase):
    """Verify reproducibility, counts, column mapping, and intentional edge cases."""

    def test_same_seed_produces_identical_files(self):
        with TemporaryDirectory() as dir_a, TemporaryDirectory() as dir_b:
            path_a, path_b = Path(dir_a), Path(dir_b)
            generate_dataset(output_dir=path_a, seed=DEFAULT_SEED)
            generate_dataset(output_dir=path_b, seed=DEFAULT_SEED)

            for filename in ("purchase_orders.csv", "goods_receipts.csv", "invoices.csv"):
                bytes_a = (path_a / filename).read_bytes()
                bytes_b = (path_b / filename).read_bytes()
                self.assertEqual(bytes_a, bytes_b, f"Mismatch across runs for {filename}")
                self.assertEqual(
                    bytes_a,
                    (DEFAULT_OUTPUT_DIR / filename).read_bytes(),
                    f"Committed {filename} differs from seed={DEFAULT_SEED} output",
                )

    def test_counts_and_dto_mapping(self):
        pos, grs, invs = load_dataset(DEFAULT_OUTPUT_DIR)
        self.assertEqual(150, len(pos))
        self.assertGreaterEqual(len(grs), 140)
        self.assertEqual(120, len(invs))
        self.assertTrue(all(isinstance(po.unit_price_minor, int) for po in pos))
        self.assertTrue(all(isinstance(inv.unit_price_minor, int) for inv in invs))

    def test_discrepancy_rate_and_intentional_edge_cases(self):
        pos, grs, invs = load_dataset(DEFAULT_OUTPUT_DIR)
        po_ids = {po.po_id for po in pos}
        gr_po_ids = {gr.po_id for gr in grs}

        gaps_by_inv = _classify_invoice_gaps(pos, grs, invs)
        discrepant = [inv_id for inv_id, kinds in gaps_by_inv.items() if kinds]
        self.assertEqual(30, len(discrepant))  # 25% of 120 invoices

        self.assertEqual([], gaps_by_inv["INV-001"])
        self.assertEqual(["quantity_excess"], gaps_by_inv["INV-002"])
        self.assertEqual(["quantity_excess", "price_variance"], gaps_by_inv["INV-003"])
        self.assertEqual(["price_variance"], gaps_by_inv["INV-004"])
        self.assertEqual(["duplicate_invoice"], gaps_by_inv["INV-005"])
        self.assertEqual(["duplicate_invoice"], gaps_by_inv["INV-006"])
        self.assertEqual(["missing_po"], gaps_by_inv["INV-007"])
        self.assertEqual(["missing_gr"], gaps_by_inv["INV-008"])
        self.assertEqual(["item_mismatch"], gaps_by_inv["INV-009"])
        self.assertEqual([], gaps_by_inv["INV-031"])
        self.assertEqual([], gaps_by_inv["INV-032"])

        # Verify intentional missing links in raw tables.
        inv_007 = next(inv for inv in invs if inv.inv_id == "INV-007")
        self.assertNotIn(inv_007.po_id, po_ids)

        inv_008 = next(inv for inv in invs if inv.inv_id == "INV-008")
        self.assertIn(inv_008.po_id, po_ids)
        self.assertNotIn(inv_008.po_id, gr_po_ids)

        # Verify split receipts accumulate for PO-032.
        po_032_grs = [gr for gr in grs if gr.po_id == "PO-032"]
        self.assertEqual(2, len(po_032_grs))
        self.assertEqual(100, sum(gr.qty_received for gr in po_032_grs))

    def test_generate_dataset_validates_count_bounds(self):
        with TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            for po_count, invoice_count in (
                (119, 35),
                (901, 120),
                (120, 34),
                (120, 121),
            ):
                with self.assertRaises(ValueError):
                    generate_dataset(output_dir=out, po_count=po_count, invoice_count=invoice_count)

            counts = generate_dataset(output_dir=out, seed=DEFAULT_SEED, po_count=120, invoice_count=120)
            self.assertEqual(120, counts["purchase_orders"])
            self.assertEqual(120, counts["invoices"])
