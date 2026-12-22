"""Toolpath statistics from exact G-code: per-feature segment-length distribution, layer inventory.

Used for ladder level 6 (path-complexity check against a control, support presence, first layers).
Arcs (G2/G3) are approximated by their chord; that under-counts length but not segment counts.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evidence import ARG_RE, LAYER_RE, open_gcode

MOVE = re.compile(r"^G([0123])\b(.*)")
E_ARG = re.compile(r"\bE(-?(?:\d+(?:\.\d*)?|\.\d+))")


def _line_width(config: dict, default: float = 0.4) -> float:
    for key in ("line_width", "nozzle_diameter"):
        raw = config.get(key)
        if raw:
            try:
                return float(str(raw).split(",")[0].split(";")[0])
            except ValueError:
                pass
    return default


def path_stats(source, line_width: float | None = None) -> dict:
    path, temporary, member = open_gcode(Path(source))
    try:
        config: dict = {}
        in_config = False
        feature = "Unknown"
        layer = 0
        x = y = 0.0
        absolute_xy, absolute_e, last_e = True, False, 0.0
        lengths: dict[str, list[float]] = defaultdict(list)
        layer_features: dict[int, set] = defaultdict(set)
        layer_length: dict[int, float] = defaultdict(float)
        with open(path, encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                line = raw.strip()
                if line == "; CONFIG_BLOCK_START":
                    in_config = True
                    continue
                if line == "; CONFIG_BLOCK_END":
                    in_config = False
                    continue
                if in_config and "=" in line and line.startswith(";"):
                    k, v = line[1:].split("=", 1)
                    config[k.strip()] = v.strip()
                    continue
                if line.startswith("; FEATURE:"):
                    feature = line.split(":", 1)[1].strip()
                    continue
                m = LAYER_RE.match(line)
                if m:
                    layer = int(m.group(1))
                    continue
                if line == "G90":
                    absolute_xy = True
                elif line == "G91":
                    absolute_xy = False
                elif line == "M82":
                    absolute_e = True
                elif line == "M83":
                    absolute_e = False
                mv = MOVE.match(line)
                if not mv:
                    if line.startswith("G92"):
                        e = E_ARG.search(line)
                        if e:
                            last_e = float(e.group(1))
                    continue
                args = {k: float(v) for k, v in ARG_RE.findall(mv.group(2))}
                nx = (x + args["X"]) if ("X" in args and not absolute_xy) else args.get("X", x)
                ny = (y + args["Y"]) if ("Y" in args and not absolute_xy) else args.get("Y", y)
                extruding = False
                if "E" in args:
                    extruding = (args["E"] - last_e > 1e-9) if absolute_e else args["E"] > 1e-9
                    last_e = args["E"] if absolute_e else last_e
                if extruding and (nx != x or ny != y):
                    seg = float(np.hypot(nx - x, ny - y))
                    lengths[feature].append(seg)
                    layer_features[layer].add(feature)
                    layer_length[layer] += seg
                x, y = nx, ny
        width = line_width or _line_width(config)
        features = {}
        for name, segs in lengths.items():
            arr = np.asarray(segs)
            features[name] = {
                "segments": int(len(arr)),
                "total_length_mm": float(arr.sum()),
                "median_segment_mm": float(np.median(arr)),
                "short_segments_below_line_width": int((arr < width).sum()),
                "short_fraction": float((arr < width).mean()),
            }
        return {
            "member": member,
            "line_width_mm": width,
            "features": features,
            "layers_with_extrusion": sorted(layer_features),
            "first_layer_features": sorted(layer_features.get(min(layer_features), [])) if layer_features else [],
            "support_layer_count": sum(1 for f in layer_features.values() if {"Support", "Support interface"} & f),
            "layer_extrusion_length_mm": {str(k): v for k, v in sorted(layer_length.items())},
        }
    finally:
        if temporary:
            temporary.cleanup()


def compare_path_complexity(candidate: dict, control: dict, features=("Internal solid infill", "Sparse infill", "Outer wall"),
                            count_ratio_limit: float = 1.5, short_fraction_rise: float = 0.15) -> dict:
    """Flag a large increase in short segments relative to a control (orientation/process warning)."""
    findings = []
    for name in features:
        a, b = candidate["features"].get(name), control["features"].get(name)
        if not a or not b:
            continue
        ratio = a["segments"] / max(b["segments"], 1)
        rise = a["short_fraction"] - b["short_fraction"]
        internal = name != "Outer wall"  # a dense outer-wall field can be intentional surface fidelity
        flagged = internal and ratio >= count_ratio_limit and rise >= short_fraction_rise
        findings.append({"feature": name, "segment_ratio_vs_control": ratio,
                         "short_fraction_rise": rise, "flagged": flagged,
                         "note": "orientation/process warning: explain or redesign" if flagged else ""})
    return {"findings": findings, "any_flagged": any(f["flagged"] for f in findings)}
