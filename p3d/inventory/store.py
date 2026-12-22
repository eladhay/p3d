"""Component inventory with three separate claims: procurement, stock, use evidence.

An order or shipment proves neither arrival nor dimensional suitability. Only ``physically_measured`` or
``function_checked`` evidence may anchor a fit- or safety-critical decision.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

PROCUREMENT = ("ordered", "shipped", "delivered", "discrepancy", "user_reported")
USE_EVIDENCE = ("listing_only", "label_verified", "physically_measured", "function_checked", "quarantined")
ANCHORING = ("physically_measured", "function_checked")
DATA = Path(__file__).with_name("inventory.json")
EXAMPLE = Path(__file__).with_name("example.json")


@dataclass
class Item:
    id: str
    category: str
    description: str
    procurement: str = "ordered"
    ordered_quantity: int = 0
    received_quantity: int = 0
    reserved_quantity: int = 0
    consumed_quantity: int = 0
    use_evidence: str = "listing_only"
    provisional: bool = False
    open_verification: str = ""
    measured: dict = field(default_factory=dict)   # e.g. {"id_mm": [7.98, 8.02], "tool": "caliper", "date": "..."}
    notes: str = ""

    @property
    def verified_stock(self) -> int:
        """'Ordered' and 'shipped' mean zero verified stock; so does stock set aside as quarantined."""
        if self.procurement != "delivered" or self.provisional or self.use_evidence == "quarantined":
            return 0
        return max(self.received_quantity - self.consumed_quantity, 0)

    @property
    def available(self) -> int:
        return max(self.verified_stock - self.reserved_quantity, 0)

    def can_anchor_fit(self) -> bool:
        return self.use_evidence in ANCHORING


class Inventory:
    def __init__(self, items: Optional[list[Item]] = None, path: Optional[Path] = None):
        self.items = {i.id: i for i in (items or [])}
        self.path = path

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Inventory":
        """Start empty. Only an explicit file can supply component records."""
        if path is None:
            return cls()
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls([Item(**row) for row in raw["items"]], p)

    def save(self, path: Optional[str] = None) -> None:
        """Persist a private copy outside the package, never the bundled defaults or example."""
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("specify an inventory file outside the package")
        if target.is_symlink() or Path(__file__).resolve().parents[1] in target.resolve().parents or (
            target.exists() and target.stat().st_nlink > 1
        ):
            raise ValueError("keep inventory in a separate, unlinked file outside the package")
        target.write_text(json.dumps({"items": [asdict(i) for i in self.items.values()]}, indent=2) + "\n", encoding="utf-8")

    def get(self, item_id: str) -> Item:
        if item_id not in self.items:
            raise KeyError(f"unknown inventory id {item_id!r}")
        return self.items[item_id]

    # -- lifecycle --------------------------------------------------------------------------
    def receive(self, item_id: str, quantity: int, note: str = "") -> Item:
        it = self.get(item_id)
        it.procurement, it.received_quantity, it.provisional = "delivered", quantity, False
        it.notes = (it.notes + " " + note).strip()
        return it

    def record_measurement(self, item_id: str, measured: dict, function_checked: bool = False) -> Item:
        if not isinstance(measured, dict) or not measured:   # nothing measured is no evidence to promote on
            raise ValueError(f"{item_id}: a measurement needs at least one measured value")
        it = self.get(item_id)
        it.measured.update(measured)
        it.use_evidence = "function_checked" if function_checked else "physically_measured"
        return it

    def reserve(self, item_id: str, quantity: int) -> Item:
        it = self.get(item_id)
        if quantity < 0:  # a negative reservation would release units nobody reserved (fabricated availability)
            raise ValueError(f"{item_id}: cannot reserve a negative quantity ({quantity})")
        if quantity > it.available:
            raise ValueError(f"{item_id}: cannot reserve {quantity}; verified available is {it.available}")
        it.reserved_quantity += quantity
        return it

    def consume(self, item_id: str, quantity: int) -> Item:
        """After assembly: subtract installed/damaged/scrapped units and release the reservation."""
        it = self.get(item_id)
        if quantity < 0:  # negative consumption would un-consume units and fabricate stock
            raise ValueError(f"{item_id}: cannot consume a negative quantity ({quantity})")
        it.consumed_quantity += quantity
        it.reserved_quantity = max(it.reserved_quantity - quantity, 0)
        return it

    # -- BOM ----------------------------------------------------------------------------------
    def check_bom(self, bom: list[dict]) -> dict:
        """bom rows: {id, required_quantity, fit_critical(bool), interface_dimensions(optional)}.

        Rows naming the same item draw on the same stock: their demand is summed and each is checked against the
        total. A quantity must be a whole number, not negative."""
        rows, blockers = [], []
        need: list[Optional[int]] = [_whole(line.get("required_quantity")) for line in bom]
        total: dict = {}
        for line, n in zip(bom, need):
            if n is not None:
                total[line["id"]] = total.get(line["id"], 0) + n
        short = set()
        for line, n in zip(bom, need):
            it = self.items.get(line["id"])
            if it is None:
                rows.append({**line, "status": "unknown_item"})
                blockers.append(f"{line['id']}: not in inventory")
                continue
            if n is None:
                rows.append({**line, "status": "invalid_quantity"})
                blockers.append(f"{it.id}: required_quantity {line.get('required_quantity')!r} is not a whole number "
                                "of units (0, 1, 2, ...)")
                continue
            want = total[it.id]
            status = "ok" if it.available >= want else "insufficient_verified_stock"
            row = {**line, "status": status, "total_required": want, "verified_available": it.available,
                   "procurement": it.procurement, "use_evidence": it.use_evidence}
            if status != "ok" and it.id not in short:
                short.add(it.id)
                blockers.append(f"{it.id}: need {want}, verified available {it.available} "
                                f"(procurement={it.procurement}, use_evidence={it.use_evidence}); an order or "
                                "shipment proves zero stock")
            if line.get("fit_critical") and not it.can_anchor_fit():
                row["fit_anchor"] = "unmeasured"
                blockers.append(f"{it.id}: fit-critical interface cannot be anchored to an unmeasured item "
                                f"({it.open_verification or 'measure it first'})")
            rows.append(row)
        return {"lines": rows, "blockers": blockers, "buildable": not blockers}


def _whole(value) -> Optional[int]:
    """A count of units: a non-negative whole number (or its digits); None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return int(value) if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None
