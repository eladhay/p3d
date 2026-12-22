"""Measurement contract and tolerance stack (skill: 'Core workflow' step 2, 'Learned defaults').

A measurement contract lists every fit-relevant dimension with its *provenance*. A tolerance stack turns a
measured object into a CAD dimension while making it impossible to apply one allowance twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

PROVENANCE = ("user_measured", "derived", "nominal_cad", "predicted_as_printed")
KINDS = ("extent_x", "extent_y", "extent_z", "volume", "min_z", "inner_diameter", "inner_x", "inner_y",
         "inner_z", "wall_thickness", "clearance", "bore_diameter", "depth", "other")
# Kinds the deterministic engine can verify from a mesh alone. Everything else is reported as unverified.
AUTO_VERIFIABLE = ("extent_x", "extent_y", "extent_z", "volume", "min_z")
APPLIED_IN = ("cad", "slicer", "none")


def validate_contract(items: list[dict]) -> list[str]:
    problems = []
    for i, item in enumerate(items):
        where = f"contract[{i}] ({item.get('name', '?')})"
        for key in ("name", "kind", "expected", "provenance"):
            if key not in item:
                problems.append(f"{where}: missing '{key}'")
        if item.get("kind") not in KINDS:
            problems.append(f"{where}: kind must be one of {', '.join(KINDS)}")
        if item.get("provenance") not in PROVENANCE:
            problems.append(f"{where}: provenance must be one of {', '.join(PROVENANCE)}")
    return problems


def check_contract(items: list[dict], combined_metrics: dict) -> dict:
    """Compare auto-verifiable items to measured mesh values; list the rest as still-unverified."""
    checked, unverified = [], []
    extents = combined_metrics["extents"]
    bounds = combined_metrics["bounds"]
    for item in items:
        kind, expected = item["kind"], item["expected"]
        tol = float(item.get("tolerance", 0.05))
        if kind in AUTO_VERIFIABLE:
            actual = {"extent_x": extents[0], "extent_y": extents[1], "extent_z": extents[2],
                      "volume": combined_metrics["volume"], "min_z": bounds[0][2]}[kind]
            delta = actual - float(expected)
            checked.append({**item, "actual": actual, "delta": delta, "tolerance": tol,
                            "passed": abs(delta) <= tol})
        else:
            unverified.append({**item, "reason": "needs a cross-section, layer, or physical measurement"})
    return {"checked": checked, "unverified": unverified,
            "all_checked_passed": all(c["passed"] for c in checked)}


@dataclass
class Allowance:
    name: str
    value_mm: float
    applied_in: str = "cad"        # cad | slicer | none
    note: str = ""


@dataclass
class ToleranceStack:
    """measured object + uncertainty + intended clearance + process bias + material + post-processing.

    Defaults follow the skill: assume a calibrated printer (process bias 0) and never invent a generic
    shrinkage percentage. ``material_shrink_fraction`` stays ``None`` unless verified data is supplied.
    """

    measured_mm: float
    measurement_uncertainty_mm: float = 0.0
    intended_clearance_mm: float = 0.0     # + clearance (hole larger / pin smaller), - interference
    process_bias_mm: float = 0.0
    process_bias_applied_in: str = "none"
    material_shrink_fraction: Optional[float] = None
    material_shrink_applied_in: str = "none"
    post_processing_mm: float = 0.0
    post_processing_applied_in: str = "none"
    feature: str = "hole"                  # hole (internal: add clearance) | pin (external: subtract)
    extras: list[Allowance] = field(default_factory=list)

    def _allowances(self) -> list[Allowance]:
        rows = [
            Allowance("measurement_uncertainty", self.measurement_uncertainty_mm, "cad"),
            Allowance("intended_clearance", self.intended_clearance_mm, "cad"),
            Allowance("process_bias", self.process_bias_mm, self.process_bias_applied_in),
            Allowance("post_processing", self.post_processing_mm, self.post_processing_applied_in),
        ]
        if self.material_shrink_fraction is not None:
            rows.append(Allowance("material_shrink", self.measured_mm * self.material_shrink_fraction,
                                  self.material_shrink_applied_in))
        return rows + list(self.extras)

    def resolve(self) -> dict:
        """Split the stack into a CAD dimension and a slicer compensation, both signed by ``feature``.

        A positive allowance enlarges a hole and shrinks a pin wherever it is applied, so
        ``cad_dimension_mm = measured + sign * cad_total`` and ``slicer_compensation_mm = sign * slicer_total``
        with sign +1 for a hole and -1 for a pin: the slicer value is the signed size change to dial into the
        slicer (positive enlarges the feature, negative shrinks it).
        """
        problems = []
        for a in self._allowances():
            if a.applied_in not in APPLIED_IN:
                problems.append(f"{a.name}: applied_in must be one of {APPLIED_IN}")
        # 'Never apply the same compensation twice': one allowance name cannot be in both cad and slicer.
        names: dict[str, set] = {}
        for a in self._allowances():
            names.setdefault(a.name, set()).add(a.applied_in)
        for name, where in names.items():
            if {"cad", "slicer"} <= where:
                problems.append(f"{name} is applied in both CAD and slicer (double compensation)")
        sign = 1.0 if self.feature == "hole" else -1.0
        cad_total = sum(a.value_mm for a in self._allowances() if a.applied_in == "cad")
        slicer_total = sum(a.value_mm for a in self._allowances() if a.applied_in == "slicer")
        return {
            "feature": self.feature,
            "measured_mm": self.measured_mm,
            "cad_dimension_mm": self.measured_mm + sign * cad_total,
            "slicer_compensation_mm": (sign * slicer_total) or 0.0,   # signed like the CAD path; no -0.0
            "allowances": [a.__dict__ for a in self._allowances()],
            "uncompensated_allowances": [a.name for a in self._allowances() if a.applied_in == "none" and a.value_mm],
            "problems": problems,
            "note": "process bias is 0 unless observed behavior says otherwise; no generic shrinkage is invented",
        }
