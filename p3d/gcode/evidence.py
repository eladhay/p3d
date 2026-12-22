#!/usr/bin/env python3
"""Deterministic, read-only evidence tools for Bambu telemetry and G-code."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


LAYER_RE = re.compile(r";\s*layer num/total_layer_count:\s*(\d+)/(\d+)", re.I)
MOVE_RE = re.compile(r"^G([0123])\s+(.*)")
ARG_RE = re.compile(r"([XYZIJE])(-?(?:\d+(?:\.\d*)?|\.\d+))")
TOOL_RE = re.compile(r"^T(\d+)(?:\s|$)")
KV_RE = re.compile(r";\s*([^=]+?)\s*=\s*(.*)$")
FEATURE_COLORS = {
    "Outer wall": "#e53935", "Overhang wall": "#f4511e", "Inner wall": "#fb8c00",
    "Bottom surface": "#43a047", "Top surface": "#00897b", "Sparse infill": "#8e24aa",
    "Internal solid infill": "#5e35b1", "Gap infill": "#3949ab", "Bridge": "#00acc1",
    "Support": "#6d4c41", "Support interface": "#d81b60",
    "Floating vertical shell": "#546e7a", "Custom": "#757575",
}
CRITICAL_FEATURES = {
    "Bridge", "Support", "Support interface", "Floating vertical shell", "Overhang wall",
    "Top surface", "Bottom surface",
}
HMS_LEVELS = {0: "unknown", 1: "fatal", 2: "serious", 3: "common", 4: "info"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def slice_result_problems(payload) -> list:
    """Native slice acceptance rule for a Studio result.json: return_code 0 AND error_string 'Success.'."""
    if not isinstance(payload, dict):
        return ["result.json is not a JSON object"]
    problems = []
    if payload.get("return_code") != 0:
        problems.append(f"return_code={payload.get('return_code')!r}")
    if payload.get("error_string") != "Success.":
        problems.append(f"error_string={payload.get('error_string')!r}")
    return problems


def merge_lists(old, new):
    if not new:
        return []
    for key in ("id", "node"):
        if all(isinstance(item, dict) and key in item for item in old + new):
            order = []
            indexed = {}
            for item in old + new:
                ident = str(item[key])
                if ident not in indexed:
                    order.append(ident)
                    indexed[ident] = item
                else:
                    indexed[ident] = deep_merge(indexed[ident], item)
            return [indexed[ident] for ident in order]
    return new


def deep_merge(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        result = dict(old)
        for key, value in new.items():
            result[key] = deep_merge(result[key], value) if key in result else value
        return result
    if isinstance(old, list) and isinstance(new, list):
        return merge_lists(old, new)
    return new


def telemetry_payload(value):
    if not isinstance(value, dict):
        return None
    candidate = value.get("print", value)
    return candidate if isinstance(candidate, dict) else None


def hms_catalog(catalog_dir):
    found = defaultdict(list)
    if not catalog_dir or not Path(catalog_dir).is_dir(): return found
    def visit(value, catalog):
        if isinstance(value, dict):
            if isinstance(value.get("ecode"), str) and isinstance(value.get("intro"), str):
                found[value["ecode"].upper()].append({"catalog": catalog, "message": value["intro"]})
            for child in value.values(): visit(child, catalog)
        elif isinstance(value, list):
            for child in value: visit(child, catalog)
    for path in sorted(Path(catalog_dir).glob("hms_en_*.json")):
        try: visit(json_load(path), path.name)
        except (OSError, UnicodeError, json.JSONDecodeError): continue
    return found


def decode_hms_item(item, catalog):
    if not isinstance(item, dict) or not isinstance(item.get("attr"), int) or not isinstance(item.get("code"), int):
        return None
    attr, code = item["attr"], item["code"]
    ecode = f"{(attr >> 24) & 255:02X}{(attr >> 16) & 255:02X}{(attr >> 8) & 255:02X}{attr & 255:02X}00{code >> 16:02X}{code & 65535:04X}"
    hits = catalog.get(ecode, [])
    messages = sorted({hit["message"] for hit in hits})
    return {"attr": attr, "code": code, "long_error_code": ecode,
            "severity": HMS_LEVELS.get(code >> 16, "unknown"),
            "message": messages[0] if len(messages) == 1 else None,
            "catalog_match_count": len(hits), "catalogs": sorted({hit["catalog"] for hit in hits}),
            "catalog_text_ambiguous": len(messages) > 1, "catalog_text_missing": not messages}


def summarize_state(state, source_count, timestamps, regressions, catalog_dir=None):
    ams = state.get("ams") if isinstance(state.get("ams"), dict) else {}
    units = ams.get("ams") if isinstance(ams.get("ams"), list) else []
    trays = [tray for unit in units if isinstance(unit, dict)
             for tray in unit.get("tray", []) if isinstance(tray, dict)]
    cfg = state.get("cfg")
    try:
        cfg_bits = int(cfg, 16) if isinstance(cfg, str) else int(cfg)
    except (TypeError, ValueError):
        cfg_bits = None
    device = state.get("device") if isinstance(state.get("device"), dict) else {}
    extruder = device.get("extruder") if isinstance(device.get("extruder"), dict) else {}
    extruders = extruder.get("info") if isinstance(extruder.get("info"), list) else []
    groups = [(item.get("id"), entry) for item in extruders if isinstance(item, dict)
              for entry in item.get("filam_bak", []) if isinstance(item.get("filam_bak"), list)
              and isinstance(entry, int)]
    tray_index = {}
    for unit in units:
        if not isinstance(unit, dict): continue
        try: unit_id = int(unit.get("id"))
        except (TypeError, ValueError): continue
        for tray in unit.get("tray", []):
            if not isinstance(tray, dict): continue
            try: slot_id = int(tray.get("id"))
            except (TypeError, ValueError): continue
            index = unit_id if 128 <= unit_id <= 153 else unit_id * 4 + slot_id
            tray_index[index] = {"ams_id": unit_id, "slot_id": slot_id}
    decoded_groups = []
    for extruder_id, mask in groups:
        indices = [i for i in range(16) if mask & (1 << i)]
        indices += [128 + i - 16 for i in range(16, 24) if mask & (1 << i)]
        indices += [i for i in range(24, 28) if mask & (1 << i)]
        decoded_groups.append({"extruder_id": extruder_id, "bitmask": mask, "tray_indices": indices,
                               "matched_slots": [tray_index[i] for i in indices if i in tray_index],
                               "all_slots_matched": all(i in tray_index for i in indices)})
    hms = state.get("hms") if isinstance(state.get("hms"), list) else []
    catalog = hms_catalog(catalog_dir)
    decoded_hms = [decoded for item in hms if (decoded := decode_hms_item(item, catalog)) is not None]
    return {
        "source_message_count": source_count,
        "device_timestamp_count": len(timestamps),
        "device_timestamp_regressions": regressions,
        "latest_device_timestamp": max(timestamps) if timestamps else None,
        "operational": {
            "state": state.get("gcode_state"), "progress_percent": state.get("mc_percent"),
            "current_layer": state.get("layer_num"), "total_layers": state.get("total_layer_num"),
            "remaining_minutes": state.get("mc_remaining_time"), "print_error": state.get("print_error"),
            "temperatures_present": all(key in state for key in
                                        ("bed_temper", "bed_target_temper", "nozzle_temper", "nozzle_target_temper")),
            "job_identity_present": all(key in state for key in
                                        ("task_id", "subtask_id", "project_id", "profile_id", "plate_idx")),
        },
        "ams": {
            "unit_count": len(units), "tray_count": len(trays),
            "occupied_tray_count": sum(bool(t.get("tray_type") or t.get("tray_info_idx")) for t in trays),
            "route_present": all(key in ams for key in ("tray_now", "tray_pre", "tray_tar")),
            "humidity_unit_count": sum("humidity_raw" in unit for unit in units if isinstance(unit, dict)),
            "temperature_unit_count": sum("temp" in unit for unit in units if isinstance(unit, dict)),
            "auto_refill_enabled": bool((cfg_bits >> 18) & 1) if cfg_bits is not None else None,
            "auto_refill_group_field_present": any("filam_bak" in item for item in extruders if isinstance(item, dict)),
            "auto_refill_group_entry_count": len(groups),
            "auto_refill_groups": decoded_groups,
        },
        "hms": {
            "active_item_count": len(hms),
            "decoded_items": decoded_hms,
            "all_items_decoded_unambiguously": bool(decoded_hms) and len(decoded_hms) == len(hms)
                and all(not item["catalog_text_missing"] and not item["catalog_text_ambiguous"] for item in decoded_hms),
        },
    }


def hex_capability_bit(value, bit):
    """Decode one Studio-style hexadecimal capability bit without retaining the mask."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return bool((int(value.strip(), 16) >> bit) & 1)
    except ValueError:
        return None


def integer_capability_bit(value, bit):
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return bool((value >> bit) & 1)


def telemetry_timeline_snapshot(state):
    ams = state.get("ams") if isinstance(state.get("ams"), dict) else {}
    device = state.get("device") if isinstance(state.get("device"), dict) else {}
    extruder = device.get("extruder") if isinstance(device.get("extruder"), dict) else {}
    nozzle = device.get("nozzle") if isinstance(device.get("nozzle"), dict) else {}
    xcam = state.get("xcam") if isinstance(state.get("xcam"), dict) else {}
    external_assist_current = hex_capability_bit(state.get("fun"), 48)
    external_assist_legacy = integer_capability_bit(state.get("flag3"), 16)
    external_assist_supported = None
    if external_assist_current is not None or external_assist_legacy is not None:
        external_assist_supported = bool(external_assist_current or external_assist_legacy)
    extruders = []
    for item in extruder.get("info", []):
        if not isinstance(item, dict):
            continue
        extruders.append({
            key: item.get(key)
            for key in ("id", "hnow", "hpre", "htar", "snow", "spre", "star", "stat")
        })
    extruder_state = extruder.get("state")
    decoded_extruder_state = None
    if isinstance(extruder_state, int) and not isinstance(extruder_state, bool):
        switch_state = (extruder_state >> 12) & 0x7
        decoded_extruder_state = {
            "raw": extruder_state,
            "total_extruder_count": extruder_state & 0xF,
            "current_extruder_id": (extruder_state >> 4) & 0xF,
            "target_extruder_id": (extruder_state >> 8) & 0xF,
            "switch_state": switch_state,
            "switch_state_name": {
                0: "idle", 1: "busy", 2: "switching", 3: "switching_failed",
            }.get(switch_state, "unknown"),
            "loading_extruder_id": (extruder_state >> 15) & 0xF,
            "busy_loading": bool((extruder_state >> 19) & 1),
        }
    return {
        "state": state.get("gcode_state"),
        "layer": state.get("layer_num"),
        "total_layers": state.get("total_layer_num"),
        "stage_current": state.get("stg_cur"),
        "stage_queue": state.get("stg") if isinstance(state.get("stg"), list) else [],
        "stage_countdown_seconds": state.get("stg_cd"),
        "mc_print_stage": state.get("mc_print_stage"),
        "mc_print_sub_stage": state.get("mc_print_sub_stage"),
        "mc_stage": state.get("mc_stage"),
        "print_calibration_option": state.get("print_cali_option"),
        "calibration_version": state.get("cali_version"),
        "ams_status": state.get("ams_status"),
        "ams_calibration_status": ams.get("cali_stat"),
        "tray_now": ams.get("tray_now"),
        "tray_previous": ams.get("tray_pre"),
        "tray_target": ams.get("tray_tar"),
        "extruders": extruders,
        "extruder_system": decoded_extruder_state,
        "nozzle_source_id": nozzle.get("src_id"),
        "nozzle_target_id": nozzle.get("tar_id"),
        "nozzle_state": nozzle.get("state"),
        "first_layer_inspector_enabled": xcam.get("first_layer_inspector"),
        "external_spool_change_assist_supported": external_assist_supported,
        "external_spool_change_assist_capability_source": (
            "fun_bit_48" if external_assist_current is True
            else "flag3_bit_16" if external_assist_legacy is True
            else "reported_unsupported" if external_assist_supported is False
            else "not_reported"
        ),
    }


def cmd_state(args):
    source = Path(args.source)
    paths = sorted(list(source.glob("cloud-*.json")) + list(source.glob("local-*.json")),
                   key=lambda path: (path.stat().st_mtime_ns, path.name)) if source.is_dir() else [source]
    state = {}
    timestamps = []
    regressions = 0
    previous = None
    used = 0
    timeline = []
    previous_snapshot = None
    for path in paths:
        value = json_load(path)
        values = value if isinstance(value, list) else [value]
        for item in values:
            payload = telemetry_payload(item)
            if payload is None:
                continue
            timestamp = payload.get("t_utc")
            if isinstance(timestamp, int):
                if previous is not None and timestamp < previous:
                    regressions += 1
                previous = timestamp
                timestamps.append(timestamp)
            state = deep_merge(state, payload)
            used += 1
            snapshot = telemetry_timeline_snapshot(state)
            if snapshot != previous_snapshot:
                timeline.append({
                    "source_message_index": used - 1,
                    "device_timestamp": timestamp if isinstance(timestamp, int) else None,
                    **snapshot,
                })
                previous_snapshot = snapshot
    observed_stages = sorted({
        stage
        for event in timeline
        for stage in ([event["stage_current"]] + event["stage_queue"])
        if isinstance(stage, int)
    })
    report = {
        "schema_version": 1,
        "summary": summarize_state(state, used, timestamps, regressions, args.hms_catalog_dir),
        "timeline": {
            "change_count": len(timeline),
            "observed_stage_ids": observed_stages,
            "events": timeline,
            "sanitized": True,
        },
    }
    if args.include_raw:
        report["accumulated_state"] = state
    output_json(report, args.output)


def open_gcode(source: Path):
    temporary = None
    if zipfile.is_zipfile(source):
        archive = zipfile.ZipFile(source)
        names = archive.namelist()
        candidates = [name for name in names if name.lower().endswith(".gcode")]
        if len(candidates) != 1:
            archive.close()
            raise ValueError(f"expected exactly one embedded G-code, found {len(candidates)}")
        temporary = tempfile.TemporaryDirectory(prefix="bambu-gcode-")
        target = Path(temporary.name) / "plate.gcode"
        with archive.open(candidates[0]) as incoming, target.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        return target, temporary, candidates[0]
    return source, temporary, None


def scan_gcode(path: Path):
    header, config = {}, {}
    block = None
    layers = set()
    features = Counter()
    tools = Counter()
    tool = 0
    tool_changes = 0
    first_feature = {}
    first_tool = {}
    layer_tool_changes = set()
    tool_sequence = []
    total = None
    current_layer = 0
    colors = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = raw.strip()
            if line == "; HEADER_BLOCK_START": block = header; continue
            if line == "; HEADER_BLOCK_END": block = None; continue
            if line == "; CONFIG_BLOCK_START": block = config; continue
            if line == "; CONFIG_BLOCK_END": block = None; continue
            if block is not None:
                match = KV_RE.match(line)
                if match: block[match.group(1).strip()] = match.group(2).strip()
            if line.lower().startswith("; filament_colour =") and not colors:
                colors = [item.strip() for item in line.split("=", 1)[1].split(";")]
            match = LAYER_RE.match(line)
            if match:
                current_layer, total = int(match.group(1)), int(match.group(2))
                layers.add(current_layer)
                continue
            if line.startswith("; FEATURE:"):
                feature = line.split(":", 1)[1].strip()
                features[feature] += 1
                first_feature.setdefault(feature, current_layer)
                continue
            match = TOOL_RE.match(line)
            if match and int(match.group(1)) < 256:
                candidate = int(match.group(1))
                if not tool_sequence or tool_sequence[-1]["tool"] != candidate:
                    tool_sequence.append({"layer": current_layer or None, "tool": candidate})
                if candidate != tool and current_layer in layers:
                    tool_changes += 1
                    layer_tool_changes.add(current_layer)
                tool = candidate
                tools[tool] += 1
                if current_layer in layers:
                    first_tool.setdefault(tool, current_layer)
    return {
        "header": header, "config": config, "layers_present": sorted(layers),
        "total_layers": total or (max(layers) if layers else None), "features": dict(features),
        "tools": sorted(tools), "tool_command_counts": dict(tools), "tool_change_count": tool_changes,
        "first_feature_layers": first_feature, "first_tool_layers": first_tool,
        "tool_change_layers": sorted(layer_tool_changes), "tool_sequence": tool_sequence,
        "filament_colors": colors,
    }


def inspect_package(source: Path, result_path=None, expected_path=None):
    result = {
        "schema_version": 1, "source": str(source.resolve()), "source_size": source.stat().st_size,
        "source_sha256": sha256(source), "is_archive": zipfile.is_zipfile(source),
    }
    gcode_path, temporary, member = open_gcode(source)
    try:
        result["gcode"] = scan_gcode(gcode_path)
        result["gcode"].update({"member": member, "sha256": sha256(gcode_path), "size": gcode_path.stat().st_size})
        if result["is_archive"]:
            with zipfile.ZipFile(source) as archive:
                bad = archive.testzip()
                result["archive"] = {"member_count": len(archive.namelist()), "crc_valid": bad is None,
                                     "first_bad_member": bad}
                md5_names = [name for name in archive.namelist() if name.lower().endswith(".gcode.md5")]
                expected_md5 = archive.read(md5_names[0]).decode("ascii").strip().lower() if len(md5_names) == 1 else None
                actual_md5 = hashlib.md5(gcode_path.read_bytes()).hexdigest()
                result["archive"].update({"gcode_md5_member": md5_names[0] if len(md5_names) == 1 else None,
                                          "gcode_md5_expected": expected_md5, "gcode_md5_actual": actual_md5,
                                          "gcode_md5_valid": expected_md5 == actual_md5})
        if result_path:
            payload = json_load(Path(result_path))
            # malformed metadata (not an object, plates not objects) reads as absent fields; the problems say why
            fields = payload if isinstance(payload, dict) else {}
            plates = fields.get("sliced_plates")
            plate = plates[0] if isinstance(plates, list) and plates and isinstance(plates[0], dict) else {}
            result["slice_result"] = {
                "return_code": fields.get("return_code"), "error_string": fields.get("error_string"),
                "warning_message": plate.get("warning_message"), "total_seconds": plate.get("total_predication"),
                "main_seconds": plate.get("main_predication"), "filament_change_times": plate.get("filament_change_times"),
                "filaments": plate.get("filaments", []), "problems": slice_result_problems(payload),
            }
        if expected_path:
            expected = json_load(Path(expected_path))
            actual = result["gcode"]["config"]
            mismatches = {key: {"expected": str(value), "actual": actual.get(key)}
                          for key, value in expected.items() if actual.get(key) != str(value)}
            result["settings_assertions"] = {"checked": len(expected), "passed": not mismatches,
                                             "mismatches": mismatches}
    finally:
        if temporary: temporary.cleanup()
    archive_ok = not result["is_archive"] or (result["archive"]["crc_valid"] and result["archive"]["gcode_md5_valid"])
    settings_ok = result.get("settings_assertions", {}).get("passed", True)
    slice_ok = not result.get("slice_result", {}).get("problems")
    result["valid"] = archive_ok and settings_ok and slice_ok
    return result


def cmd_inspect(args):
    report = inspect_package(Path(args.source), args.result, args.expect_settings)
    output_json(report, args.output)
    if not report["valid"]: return 2


def auto_layers(scan, maximum):
    reasons = defaultdict(list)
    present = scan["layers_present"]
    if not present: return reasons
    for layer in present[:2]: reasons[layer].append("initial deposition")
    reasons[present[-1]].append("final deposition")
    for feature, layer in scan["first_feature_layers"].items():
        if feature in CRITICAL_FEATURES: reasons[layer].append(f"first {feature}")
    for tool, layer in scan["first_tool_layers"].items(): reasons[layer].append(f"first tool T{tool}")
    for layer in scan["tool_change_layers"]: reasons[layer].append("tool change")
    if len(reasons) <= maximum: return reasons
    keep = {}
    for layer in sorted(reasons):
        if len(keep) >= maximum: break
        keep[layer] = reasons[layer]
    if present[-1] not in keep:
        keep.pop(sorted(keep)[-1])
        keep[present[-1]] = reasons[present[-1]]
    return defaultdict(list, keep)


def evenly_spaced_layers(present, count=8):
    """Choose deposition layers at equal quantiles, including the final layer."""
    if count < 1 or not present:
        return []
    if len(present) <= count:
        return list(present)
    selected = []
    for index in range(1, count + 1):
        offset = max(0, math.ceil(index * len(present) / count) - 1)
        layer = present[offset]
        if layer not in selected:
            selected.append(layer)
    return selected


def presentation_reasons(scan, maximum):
    """Select first/last, critical-feature, tool, and transition-neighbor layers."""
    present = scan["layers_present"]
    reasons = auto_layers(scan, maximum)
    if not present:
        return reasons
    positions = {layer: index for index, layer in enumerate(present)}
    for change in scan["tool_change_layers"]:
        index = positions.get(change)
        if index is None:
            continue
        if index > 0:
            reasons[present[index - 1]].append("before tool change")
        reasons[change].append("tool change")
        if index + 1 < len(present):
            reasons[present[index + 1]].append("after tool change")
    # A transition and its immediate context are outcome-critical and may not be
    # discarded merely because many feature-first layers were also discovered.
    mandatory = set(present[:2]) | {present[-1]} | set(scan["tool_change_layers"])
    for change in scan["tool_change_layers"]:
        index = positions.get(change)
        if index is not None:
            if index > 0:
                mandatory.add(present[index - 1])
            if index + 1 < len(present):
                mandatory.add(present[index + 1])
    if len(reasons) <= maximum or maximum < len(mandatory):
        return reasons
    selected = {layer: reasons[layer] for layer in sorted(mandatory)}
    for layer in sorted(reasons):
        if len(selected) >= maximum:
            break
        selected.setdefault(layer, reasons[layer])
    return defaultdict(list, selected)


def arc_points(start, end, center, clockwise):
    sx, sy = start; ex, ey = end; cx, cy = center
    radius = math.hypot(sx - cx, sy - cy)
    if radius == 0: return [end]
    a0, a1 = math.atan2(sy - cy, sx - cx), math.atan2(ey - cy, ex - cx)
    delta = a1 - a0
    if clockwise and delta >= 0: delta -= 2 * math.pi
    elif not clockwise and delta <= 0: delta += 2 * math.pi
    steps = max(2, int(abs(delta) * radius / 0.5))
    return [(cx + radius * math.cos(a0 + delta * i / steps),
             cy + radius * math.sin(a0 + delta * i / steps)) for i in range(1, steps + 1)]


def _extrusions(path, layers=None):
    """Every extruding move in the G-code at ``path`` (on ``layers`` only, when given) as (layer, feature, tool,
    points, z): its start and end, or an arc's points between them."""
    x = y = z = e = 0.0; xyz_abs = True; e_abs = False; layer = 0; feature = "Custom"; tool = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = raw.strip()
            match = LAYER_RE.match(line)
            if match: layer = int(match.group(1)); continue
            if line.startswith("; FEATURE:"): feature = line.split(":", 1)[1].strip(); continue
            if line == "G90": xyz_abs = True; continue
            if line == "G91": xyz_abs = False; continue
            if line == "M82": e_abs = True; continue
            if line == "M83": e_abs = False; continue
            if line.startswith("G92"):
                vals = dict(ARG_RE.findall(line)); e = float(vals["E"]) if "E" in vals else e; continue
            match = TOOL_RE.match(line)
            if match and int(match.group(1)) < 256: tool = int(match.group(1)); continue
            match = MOVE_RE.match(line)
            if not match: continue
            code = int(match.group(1)); args = {k: float(v) for k, v in ARG_RE.findall(match.group(2))}
            nx = args.get("X", x) if xyz_abs else x + args.get("X", 0)
            ny = args.get("Y", y) if xyz_abs else y + args.get("Y", 0)
            nz = args.get("Z", z) if xyz_abs else z + args.get("Z", 0)
            ne = args.get("E", e) if e_abs else e + args.get("E", 0)
            if (layers is None or layer in layers) and "E" in args and ne > e + 1e-8 and (nx != x or ny != y):
                points = [(x, y)]
                points += arc_points((x, y), (nx, ny), (x + args["I"], y + args["J"]), code == 2) \
                    if code in (2, 3) and "I" in args and "J" in args else [(nx, ny)]
                yield layer, feature, tool, points, nz
            x, y, z, e = nx, ny, nz, ne


def collect_segments(path, selected):
    segments = {item: [] for item in selected}
    meta = {item: {"features": set(), "tools": set(), "z_mm": None, "bounds_mm": None} for item in selected}
    for layer, feature, tool, points, nz in _extrusions(path, set(selected)):
        segments[layer].append({"points": points, "feature": feature, "tool": tool})
        meta[layer]["features"].add(feature); meta[layer]["tools"].add(tool); meta[layer]["z_mm"] = nz
    for layer, items in segments.items():
        points = [point for item in items for point in item["points"]]
        if points:
            xs, ys = zip(*points); meta[layer]["bounds_mm"] = [min(xs), min(ys), max(xs), max(ys)]
    return segments, meta


BED_FALLBACK = (0.0, 0.0, 330.0, 320.0)   # mm: the frame drawn when the G-code names no printable area
VIEW_MARGIN = 5.0                         # mm around the bed and the paths
OUTSIDE_TOL = 0.5                         # mm: a path point further than this outside the bed is outside it


def bed_outline(config):
    """The printer's ``printable_area`` in a G-code's config block ("0x0,256x0,...") as its polygon's corners
    [(x, y)], or None when it is missing or unreadable. A bed need not be a rectangle (an octagon, a cut corner)."""
    try:
        pts = [tuple(float(c) for c in p.split("x")) for p in str(config.get("printable_area", "")).split(",")]
        xs, ys = zip(*pts)
    except (TypeError, ValueError):
        return None
    if len(pts) < 3 or max(xs) <= min(xs) or max(ys) <= min(ys) or any(len(p) != 2 for p in pts):
        return None
    return pts


def bed_box(config):
    """(x0, y0, x1, y1): the bounds of ``bed_outline``, or None."""
    outline = bed_outline(config)
    if outline is None:
        return None
    xs, ys = zip(*outline)
    return min(xs), min(ys), max(xs), max(ys)


def bed_excluded(config):
    """The printer's ``bed_exclude_area`` (reserved, non-printable regions on the bed) as rectangles
    [(x0, y0, x1, y1)]: every four points one rectangle, as Studio reads it (a list that is not whole rectangles
    is boxed as one); [] when there is none or it is unreadable."""
    try:
        pts = [tuple(float(c) for c in p.split("x")) for p in str(config.get("bed_exclude_area", "")).split(",")
               if p.strip()]
    except (TypeError, ValueError):
        return []
    if any(len(p) != 2 for p in pts):
        return []
    groups = [pts[i:i + 4] for i in range(0, len(pts), 4)] if len(pts) % 4 == 0 else [pts]
    out = []
    for g in groups:
        if len(g) >= 3:
            xs, ys = zip(*g)
            if max(xs) > min(xs) and max(ys) > min(ys):
                out.append((min(xs), min(ys), max(xs), max(ys)))
    return out


def _in_excluded(p, q, rects):
    """Whether the straight move from ``p`` to ``q`` (one point when they are equal) enters a reserved rectangle
    more than OUTSIDE_TOL deep (Liang-Barsky clipping against each rectangle shrunk by OUTSIDE_TOL)."""
    (px, py), (qx, qy) = p, q
    dx, dy = qx - px, qy - py
    for x0, y0, x1, y1 in rects:
        x0, y0, x1, y1 = x0 + OUTSIDE_TOL, y0 + OUTSIDE_TOL, x1 - OUTSIDE_TOL, y1 - OUTSIDE_TOL
        if x0 >= x1 or y0 >= y1:
            continue
        lo, hi = 0.0, 1.0
        for d, a, b in ((dx, px - x0, x1 - px), (dy, py - y0, y1 - py)):
            if d == 0:
                if a <= 0 or b <= 0:               # on the shrunk edge is not deeper than OUTSIDE_TOL
                    lo, hi = 1.0, 0.0
                    break
                continue
            t0, t1 = (-a / d, b / d) if d > 0 else (b / d, -a / d)
            lo, hi = max(lo, t0), min(hi, t1)
        if lo < hi or (lo == hi and dx == dy == 0):
            return True
    return False


def _off_polygon(x, y, outline):
    """Whether point (x, y) lies outside the polygon ``outline`` and more than OUTSIDE_TOL from its edges."""
    inside, gap = False, math.inf
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:     # even-odd ray along +x
            inside = not inside
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-12)))
        gap = min(gap, math.hypot(x - ax - t * dx, y - ay - t * dy))
    return not inside and gap > OUTSIDE_TOL


def _convex(outline) -> bool:
    """Whether the polygon ``outline`` turns one way only (a straight path between two points on it stays on it)."""
    turns = [(bx - ax) * (cy - by) - (by - ay) * (cx - bx)
             for (ax, ay), (bx, by), (cx, cy) in zip(outline, outline[1:] + outline[:1], outline[2:] + outline[:2])]
    return all(t >= 0 for t in turns) or all(t <= 0 for t in turns)


def _line_off(p, q, outline) -> bool:
    """Whether the straight path from ``p`` to ``q`` (both on the bed) leaves the polygon ``outline`` between them,
    through a notch of a concave bed: each stretch between its crossings of the outline is tested at its middle."""
    (px, py), (qx, qy) = p, q
    dx, dy = qx - px, qy - py
    ts = [0.0, 1.0]
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue                                    # parallel: the stretches around it are tested anyway
        t = ((ax - px) * ey - (ay - py) * ex) / den
        u = ((ax - px) * dy - (ay - py) * dx) / den
        if 0 < t < 1 and 0 <= u <= 1:
            ts.append(t)
    ts.sort()
    return any(_off_polygon(px + dx * (t0 + t1) / 2, py + dy * (t0 + t1) / 2, outline)
               for t0, t1 in zip(ts, ts[1:]) if t1 - t0 > 1e-9)


def bed_check(outline, excluded=()):
    """A test of one extrusion's points against the bed: whether it reaches more than OUTSIDE_TOL outside the bed's
    polygon ``outline`` (``bed_outline``) - a point off it, or, on a concave bed, a straight move between two points
    on it that cuts across a notch - or into one of its reserved rectangles (``bed_excluded``)."""
    xs, ys = zip(*outline)
    x0, y0, x1, y1 = min(xs) + OUTSIDE_TOL, min(ys) + OUTSIDE_TOL, max(xs) - OUTSIDE_TOL, max(ys) - OUTSIDE_TOL
    # the usual rectangular bed: a point well inside its box is on the bed without the polygon test
    rect = len(outline) == 4 and len(set(xs)) == 2 and len(set(ys)) == 2
    convex = _convex(outline)

    def off(points):
        if any(not (rect and x0 <= x <= x1 and y0 <= y <= y1) and _off_polygon(x, y, outline) for x, y in points):
            return True
        if not convex and any(_line_off(p, q, outline) for p, q in zip(points, points[1:])):
            return True
        return bool(excluded) and any(_in_excluded(p, q, excluded) for p, q in zip(points, points[1:] or points))
    return off


def outside_bed(segments, outline, excluded=()):
    """How many ``segments`` leave the bed (``bed_check``); None when the bed is unknown (``outline`` None)."""
    if outline is None:
        return None
    off = bed_check(outline, excluded)
    return sum(off(s["points"]) for s in segments)


def outside_bed_all_layers(path, outline, excluded=()):
    """How many extrusions on any layer of the G-code at ``path`` leave the bed (``bed_check``), not only on the
    layers drawn; None when the bed is unknown."""
    if outline is None:
        return None
    off = bed_check(outline, excluded)
    return sum(off(points) for layer, _, _, points, _ in _extrusions(path) if layer)    # not start-G-code purges


def render_svg(path, layer, segments, meta, colors, mode, outline=None, excluded=()):
    """One layer's toolpaths as SVG, framed on the bed (``bed_outline``; BED_FALLBACK when unknown) and every path,
    whichever reaches further, with VIEW_MARGIN around them; the bed's polygon is outlined and its reserved
    rectangles (``bed_excluded``) hatched grey, so a path outside the bed or in a reserved region shows."""
    if outline is None:
        fx0, fy0, fx1, fy1 = BED_FALLBACK
        outline = [(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)]
    bxs, bys = zip(*outline)
    x0, y0, x1, y1 = min(bxs), min(bys), max(bxs), max(bys)
    pts = [p for s in segments for p in s["points"]]
    if pts:
        xs, ys = zip(*pts)
        x0, y0, x1, y1 = min(x0, min(xs)), min(y0, min(ys)), max(x1, max(xs)), max(y1, max(ys))
    x0, y0, x1, y1 = x0 - VIEW_MARGIN, y0 - VIEW_MARGIN, x1 + VIEW_MARGIN, y1 + VIEW_MARGIN
    w, h = x1 - x0, y1 - y0
    bed_path = "M" + "L".join(f"{x:.3f} {-y:.3f}" for x, y in outline) + "Z"
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{3 * w:.0f}" height="{3 * h:.0f}" '
             f'viewBox="{x0:.3f} {-y1:.3f} {w:.3f} {h:.3f}">',
             f'<rect x="{x0:.3f}" y="{-y1:.3f}" width="{w:.3f}" height="{h:.3f}" fill="#fafafa"/>',
             f'<path d="{bed_path}" fill="none" stroke="#263238" '
             'stroke-width="0.8"/>',
             *(f'<rect x="{ex0:.3f}" y="{-ey1:.3f}" width="{ex1 - ex0:.3f}" height="{ey1 - ey0:.3f}" '
               'fill="#b0bec5" fill-opacity=".5" stroke="#546e7a" stroke-width="0.4"/>'
               for ex0, ey0, ex1, ey1 in excluded),
             '<g transform="scale(1 -1)" fill="none" stroke-linecap="round" stroke-linejoin="round">']
    for segment in segments:
        if mode == "filament":
            tool = segment["tool"]; color = colors[tool] if tool < len(colors) and colors[tool].startswith("#") else "#111111"
        else: color = FEATURE_COLORS.get(segment["feature"], "#757575")
        points = " ".join(f"{x:.3f},{y:.3f}" for x, y in segment["points"])
        lines.append(f'<polyline points="{points}" stroke="{html.escape(color)}" stroke-width="0.38"/>')
    label = f'Layer {layer}, Z={meta["z_mm"] if meta["z_mm"] is not None else "?"} mm, {mode}'
    lines += ['</g>', f'<rect x="{x0 + 4:.3f}" y="{-y1 + 4:.3f}" width="180" height="18" rx="3" fill="#fff" '
              'fill-opacity=".9" stroke="#cfd8dc"/>',
              f'<text x="{x0 + 9:.3f}" y="{-y1 + 16:.3f}" font-family="sans-serif" font-size="8" fill="#263238">'
              f'{html.escape(label)}</text>', '</svg>']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_layers(source, output_dir, layer_values=None, maximum=40):
    gcode_path, temporary, member = open_gcode(source)
    try:
        scan = scan_gcode(gcode_path)
        reasons = auto_layers(scan, maximum) if layer_values is None else defaultdict(list, {x: ["requested"] for x in layer_values})
        selected = set(reasons)
        output_dir.mkdir(parents=True, exist_ok=True)
        segments, meta = collect_segments(gcode_path, selected)
        outline = bed_outline(scan["config"])
        excluded = bed_excluded(scan["config"]) if outline else []
        bed = bed_box(scan["config"])
        manifest = {"schema_version": 1, "source": str(source.resolve()), "source_sha256": sha256(source),
                    "embedded_gcode_member": member, "total_layers": scan["total_layers"],
                    "bed_mm": list(bed) if bed else None,
                    "bed_outline_mm": [list(p) for p in outline] if outline else None,
                    "bed_excluded_mm": [list(r) for r in excluded],
                    # every layer, drawn or not: a path off the bed on a layer not drawn still counts
                    "segments_outside_bed_all_layers": outside_bed_all_layers(gcode_path, outline, excluded),
                    "active_tools": scan["tools"], "tool_change_count": scan["tool_change_count"], "layers": {}}
        for layer in sorted(selected):
            for mode in ("filament", "feature"):
                render_svg(output_dir / f"layer-{layer:04d}-{mode}.svg", layer, segments[layer], meta[layer], scan["filament_colors"], mode, outline, excluded)
            manifest["layers"][str(layer)] = {"reasons": reasons[layer], "segment_count": len(segments[layer]),
                "segments_outside_bed": outside_bed(segments[layer], outline, excluded),
                "features": sorted(meta[layer]["features"]), "tools": sorted(meta[layer]["tools"]),
                "z_mm": meta[layer]["z_mm"], "bounds_mm": meta[layer]["bounds_mm"]}
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return manifest
    finally:
        if temporary: temporary.cleanup()


def model_view_role(name):
    base = Path(name).name.lower()
    if base.startswith("top_"):
        return "top"
    if base.startswith("plate_no_light_"):
        return "isometric"
    if base.startswith("plate_") and "small" not in base:
        return "isometric"
    return None


def presentation_view(layer, role, path, layer_manifest, root):
    details = layer_manifest["layers"][str(layer)]
    return {
        "role": role,
        "layer": layer,
        "z_mm": details["z_mm"],
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "tools": details["tools"],
        "features": details["features"],
        "bounds_mm": details["bounds_mm"],
    }


def build_presentation(source, out, inspection, thumbnail_paths, maximum):
    scan = inspection["gcode"]
    spaced = evenly_spaced_layers(scan["layers_present"], 8)
    critical = presentation_reasons(scan, maximum)
    selected = sorted(set(spaced) | set(critical))
    presentation_dir = out / "presentation"
    layer_dir = presentation_dir / "layers"
    rendered = render_layers(source, layer_dir, selected, maximum)

    model_views = []
    seen_roles = set()
    for path in thumbnail_paths:
        role = model_view_role(path.name)
        if role is None or role in seen_roles:
            continue
        model_views.append({
            "role": role,
            "path": str(Path("..") / path.relative_to(out)),
            "sha256": sha256(path),
        })
        seen_roles.add(role)

    spaced_views = [
        presentation_view(
            layer,
            "evenly-spaced-toolpath",
            layer_dir / f"layer-{layer:04d}-filament.svg",
            rendered,
            presentation_dir,
        )
        for layer in spaced
    ]
    critical_views = []
    for layer in sorted(critical):
        reasons = critical[layer]
        critical_views.append({
            **presentation_view(
                layer,
                "critical-toolpath",
                layer_dir / f"layer-{layer:04d}-filament.svg",
                rendered,
                presentation_dir,
            ),
            "reasons": reasons,
        })

    manifest = {
        "schema_version": 1,
        "authorization": "Evidence only. This presentation does not authorize or initiate a print.",
        "artifact_path": str(source.resolve()),
        "artifact_sha256": inspection["source_sha256"],
        "model_views": model_views,
        "evenly_spaced_toolpath_views": spaced_views,
        "critical_toolpath_views": critical_views,
        "layer_source_manifest": str((layer_dir / "manifest.json").relative_to(presentation_dir)),
        "full_bed_context_retained": rendered["bed_mm"] is not None,
        "bed_mm": rendered["bed_mm"],
        "segments_outside_bed": rendered["segments_outside_bed_all_layers"],
        "first_layer_or_underside_included": bool(
            scan["layers_present"] and scan["layers_present"][0] in critical
        ),
        "tool_change_context_complete": all(
            any(layer == item["layer"] for item in critical_views)
            for layer in scan["tool_change_layers"]
        ),
        "notes": [
            ("Each toolpath SVG is framed on the printer's whole printable area and every path, the bed outlined."
             if rendered["bed_mm"] is not None else
             "The G-code names no printable area: each toolpath SVG is framed on a 330 x 320 mm plate and every path."),
            "Filament-colored and feature-colored counterparts are generated from the exact embedded G-code.",
            "Model thumbnails are exact archive members and are not independently rendered geometry proof.",
        ],
    }
    manifest_path = presentation_dir / "presentation-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest, manifest_path


def cmd_render(args):
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    output_json(render_layers(Path(args.source), Path(args.output_dir), layers, args.max_auto_layers), None)


def cmd_bundle(args):
    source = Path(args.source); out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()): raise ValueError("output directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    before = (source.stat().st_size, source.stat().st_mtime_ns, sha256(source))
    inspection = inspect_package(source, args.result, args.expect_settings)
    (out / "artifact-report.json").write_text(json.dumps(inspection, indent=2, sort_keys=True) + "\n")
    layers = render_layers(source, out / "critical-layers", maximum=args.max_auto_layers)
    extracted = []
    thumbnail_paths = []
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            thumbs = sorted(name for name in archive.namelist()
                            if name.startswith("Metadata/") and name.lower().endswith(".png"))
            thumb_dir = out / "thumbnails"; thumb_dir.mkdir(exist_ok=True)
            for name in thumbs:
                target = thumb_dir / Path(name).name
                if target.exists():
                    raise ValueError(f"duplicate thumbnail basename in archive: {target.name}")
                target.write_bytes(archive.read(name))
                extracted.append(str(target.relative_to(out)))
                thumbnail_paths.append(target)
    presentation, presentation_path = build_presentation(
        source, out, inspection, thumbnail_paths, args.max_auto_layers
    )
    after = (source.stat().st_size, source.stat().st_mtime_ns, sha256(source))
    live = None
    if args.live_summary:
        live_path = Path(args.live_summary); live = json_load(live_path)
        (out / "live-state-summary.json").write_text(json.dumps(live, indent=2, sort_keys=True) + "\n")
    limitations = ["Camera evidence intentionally excluded."]
    if live is None:
        limitations.append("Live printer state is not included; attach a fresh p3d live-state summary before approval.")
    bundle = {"schema_version": 1, "approval_id": before[2][:16], "artifact_sha256": before[2],
              "artifact_unchanged_during_evidence_generation": before == after, "artifact_valid": inspection["valid"],
              "critical_layer_count": len(layers["layers"]), "thumbnails": extracted,
              "presentation": {
                  "manifest": str(presentation_path.relative_to(out)),
                  "manifest_sha256": sha256(presentation_path),
                  "model_view_count": len(presentation["model_views"]),
                  "evenly_spaced_toolpath_view_count": len(presentation["evenly_spaced_toolpath_views"]),
                  "critical_toolpath_view_count": len(presentation["critical_toolpath_views"]),
                  "includes_top_view": any(item["role"] == "top" for item in presentation["model_views"]),
                  "includes_first_layer_underside_toolpath": presentation["first_layer_or_underside_included"],
                  "includes_full_bed_context": presentation["full_bed_context_retained"],
              },
              "live_state_summary_included": live is not None,
              "live_state_summary_sha256": sha256(Path(args.live_summary)) if args.live_summary else None,
              "limitations": limitations,
              "authorization": "Evidence only. This bundle does not authorize or initiate a print."}
    (out / "bundle-manifest.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    summary = ["# Bambu approval evidence", "", f"Approval ID: `{bundle['approval_id']}`",
               f"Artifact SHA-256: `{bundle['artifact_sha256']}`", f"Artifact valid: `{str(bundle['artifact_valid']).lower()}`",
               f"Source unchanged: `{str(bundle['artifact_unchanged_during_evidence_generation']).lower()}`",
               f"Critical layers rendered: `{bundle['critical_layer_count']}`",
               f"Evenly spaced toolpath views: `{bundle['presentation']['evenly_spaced_toolpath_view_count']}`",
               f"Top model view included: `{str(bundle['presentation']['includes_top_view']).lower()}`",
               f"First-layer/underside path included: `{str(bundle['presentation']['includes_first_layer_underside_toolpath']).lower()}`",
               "", "This is read-only evidence; it does not start or authorize a print.", "", "## Limitations", ""]
    summary += [f"- {item}" for item in bundle["limitations"]]
    (out / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    output_json(bundle, None)
    if not inspection["valid"] or before != after: return 2


def output_json(value, target):
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if target: Path(target).write_text(text, encoding="utf-8")
    else: sys.stdout.write(text)


def parser():
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    state = sub.add_parser("state", help="Accumulate delta telemetry into a current read-only state")
    state.add_argument("source"); state.add_argument("--output"); state.add_argument("--include-raw", action="store_true")
    state.add_argument("--hms-catalog-dir", default=os.environ.get("P3D_HMS_CATALOG_DIR") or "/opt/bambu-studio/resources/hms")
    state.set_defaults(func=cmd_state)
    inspect = sub.add_parser("inspect", help="Verify a G-code file or Bambu .gcode.3mf")
    inspect.add_argument("source"); inspect.add_argument("--result"); inspect.add_argument("--expect-settings"); inspect.add_argument("--output"); inspect.set_defaults(func=cmd_inspect)
    render = sub.add_parser("render", help="Render requested or automatically selected critical layers")
    render.add_argument("source"); render.add_argument("--output-dir", required=True); render.add_argument("--layers"); render.add_argument("--max-auto-layers", type=int, default=40); render.set_defaults(func=cmd_render)
    bundle = sub.add_parser("bundle", help="Create a hash-bound, read-only approval evidence bundle")
    bundle.add_argument("source"); bundle.add_argument("--output-dir", required=True); bundle.add_argument("--result"); bundle.add_argument("--expect-settings"); bundle.add_argument("--live-summary"); bundle.add_argument("--max-auto-layers", type=int, default=40); bundle.set_defaults(func=cmd_bundle)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        print(f"bambu-evidence: {exc}", file=sys.stderr); return 2


if __name__ == "__main__": raise SystemExit(main())
