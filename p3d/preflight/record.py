"""Preflight-only record (port of the bambu-safe-print workflow's non-authorizing boundary).

The record binds one exact artifact hash to a job contract, the ladder evidence, an optional sanitized
read-only capture summary and explicit physical confirmations. It can NEVER authorize a submission:
protected nozzle mapping, camera acquisition, submission and remote control are unavailable, so the
verdict is always PREFLIGHT ONLY. Old ``ready`` / ``submitted`` / ``printing`` claims are impossible here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Optional

from ..fsutil import emit_json, sha256_file, source_record

VERDICT = "PREFLIGHT ONLY — UI-FREE SUBMISSION UNAVAILABLE"

JOB_FIELDS = [
    "original_request", "printer_and_plate_profile", "plate_index", "orientation", "nozzle_assumptions",
    "logical_materials_and_colors", "support_and_brim_strategy", "functional_surfaces",
    "strength_requirements", "filament_mapping",
]
# one entry per logical filament: where it physically comes from and what it is
MAPPING_FIELDS = ("logical_filament", "source", "material_profile", "color")
LIVE_MAX_AGE_S = 600
BUSY_STATES = {"RUNNING", "PREPARE", "PAUSE", "SLICING"}
IDLE_STATES = {"IDLE", "FINISH"}  # only these states count as idle
CLOCK_SKEW_S = 30  # a timestamp further than this in the future is implausible, as in the print manifest
RECEIPT_NAME = "capture-receipt.json"
# receipt fields (bambu_readonly_receipt.py, schema 1) that must hold the exact value for a read-only capture
RECEIPT_REQUIRED = {
    "read_only": True, "printer_security_state_mutation_requested": False,
    "saved_signed_in_session_loaded": True, "selected_printer_state_confirmed": True,
    "studio_running_readonly_diagnostic": False, "private_plugin_state_writes": 0,
    "credentials_or_access_codes_retained": False,
    # the protected operations the builder still permits beside read_only: none may have been requested
    "nozzle_mapping_requested": False, "nozzle_mapping_response_expected": False, "fresh_agent_action": False,
    "cloud_first_device_cert": False, "two_agent_trust": False,
    # monitoring is not production evidence until it is revalidated live (headless-bambu-evidence.md)
    "monitor_seconds_requested": 0, "monitor_until_layer_requested": 0,
}
HEX64 = re.compile(r"[0-9a-f]{64}")
# facts sensors cannot establish: each needs specific physical confirmation before the person prints
PHYSICAL_FACTS = [
    "bed_clear_and_plate_seated", "plate_matches_job", "surface_ready", "motion_envelope_and_waste_path_clear",
    "installed_nozzles_match", "filament_dry_and_condition_ok", "filament_quantity_sufficient",
    "external_spool_physically_loaded_if_used",
]
PROTECTED_BLOCKERS = [
    "protected H2C nozzle mapping unavailable",
    "camera / plate visual inspection unavailable",
    "print submission unavailable",
    "pause / resume / cancel unavailable",
]
FORBIDDEN_KEY = re.compile(r"(access[_-]?code|bearer|token|password|passwd|secret|serial|dev(ice)?[_-]?id|"
                           r"rfid|tray[_-]?uuid|mint|cookie|session)", re.I)
FORBIDDEN_URL = re.compile(r"https?://\S+", re.I)


class SecretLeak(ValueError):
    pass


def scan_for_secrets(value: Any, path: str = "$") -> list[str]:
    """Return paths of anything that looks like credential/serial/camera material. Records containing any are refused."""
    hits: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if FORBIDDEN_KEY.search(str(k)):
                hits.append(f"{path}.{k}")
            hits += scan_for_secrets(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            hits += scan_for_secrets(v, f"{path}[{i}]")
    elif isinstance(value, str) and FORBIDDEN_URL.search(value) and "mint" in value.lower():
        hits.append(path)
    return hits


def _slot(value) -> Optional[int]:
    """A filament slot number: a positive integer (or its digits). Slots are one-based, as build-3mf numbers them."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return int(value) if value >= 1 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value) if int(value) >= 1 else None
    return None


def check_filament_mapping(mapping, active_tools: Optional[list], gaps: list[str]) -> None:
    """Require exactly one physical source per logical filament, covering every tool the G-code uses.

    ``logical_filament`` is the one-based filament slot: G-code tool T<n> is slot n + 1 (one convention, so one row
    can never stand for two tools). Repeated rows must agree; one source cannot hold two materials or colours."""
    if not isinstance(mapping, list) or not mapping:
        return  # reported as a missing job field
    seen: dict = {}
    for i, entry in enumerate(mapping):
        missing = [f for f in MAPPING_FIELDS if not isinstance(entry, dict) or entry.get(f) in (None, "")]
        if missing:
            gaps.append(f"filament_mapping[{i}] lacks {', '.join(missing)}")
            continue
        slot = _slot(entry["logical_filament"])
        if slot is None:
            gaps.append(f"filament_mapping[{i}] logical_filament {entry['logical_filament']!r} is not a slot number "
                        "(1, 2, ...)")
            continue
        seen.setdefault(slot, []).append(tuple(str(entry[f]) for f in ("source", "material_profile", "color")))
    for logical, rows in seen.items():
        sources = {r[0] for r in rows}
        if len(sources) != 1:
            gaps.append(f"logical filament {logical} has {len(sources)} sources; exactly one is required")
        elif len(set(rows)) != 1:
            gaps.append(f"logical filament {logical} is mapped {len(set(rows))} different ways (material_profile or "
                        "color differ); exactly one is required")
    loaded: dict = {}
    for rows in seen.values():
        for source, material, color in rows:
            loaded.setdefault(source, set()).add((material, color.upper()))
    for source, held in loaded.items():
        if len(held) != 1:
            gaps.append(f"source {source!r} is given {len(held)} different materials/colours; one physical source "
                        "holds one filament")
    if active_tools is not None:
        unmapped = [t for t in active_tools if int(t) + 1 not in seen]
        if unmapped:
            gaps.append(f"G-code activates tool(s) {unmapped} with no filament_mapping entry")


def _timestamp_seconds(value) -> Optional[float]:
    """A finite device/unix timestamp in seconds (milliseconds are scaled down), or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value / 1000.0 if value > 1e11 else float(value)


def capture_digest(paths: list[Path]) -> str:
    """Capture receipt digest (name, size, bytes; sorted by name)."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        data = path.read_bytes()
        digest.update(path.name.encode("utf-8") + b"\0" + str(len(data)).encode("ascii") + b"\0")
        digest.update(data)
    return digest.hexdigest()


def check_capture_receipt(receipt: Path, gaps: list[str], now: Optional[float] = None) -> Optional[dict]:
    """Parse the sanitized capture receipt and bind it to the capture beside it. Anything unexpected is a gap.

    The receipt builder hashes every capture JSON file (the state summary and raw telemetry included) into
    ``capture_json_sha256_before_receipt`` just before it writes the receipt, so recomputing that digest proves
    the receipt was made for exactly these files and that none changed, appeared or vanished since."""
    try:
        data = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        gaps.append(f"capture receipt is unreadable ({exc.__class__.__name__})")
        return None
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        gaps.append("capture receipt is not a schema-1 read-only capture receipt")
        return None
    bad = [k for k, want in RECEIPT_REQUIRED.items() if type(data.get(k)) is not type(want) or data[k] != want]
    if bad:
        gaps.append(f"capture receipt does not attest a clean read-only capture: {', '.join(bad)}")
    recorded = data.get("recorded_at_unix")
    seconds = None if type(recorded) is not int else _timestamp_seconds(recorded)
    if seconds is None:
        gaps.append("capture receipt has no valid recorded_at_unix")
    else:
        age = (now or time.time()) - seconds
        if age < -CLOCK_SKEW_S:
            gaps.append("capture receipt timestamp is in the future")
        elif age > LIVE_MAX_AGE_S:
            gaps.append(f"capture receipt is {age / 60:.0f} min old (stale; limit {LIVE_MAX_AGE_S // 60} min)")
    files = sorted(p for p in receipt.parent.glob("*.json")
                   if p.name != RECEIPT_NAME and p.is_file() and not p.is_symlink())
    expected, count = data.get("capture_json_sha256_before_receipt"), data.get("capture_json_file_count_before_receipt")
    actual = capture_digest(files)
    if not isinstance(expected, str) or not HEX64.fullmatch(expected) or type(count) is not int:
        gaps.append("capture receipt lacks the capture digest and file count")
    elif expected != actual or count != len(files):
        gaps.append("capture receipt was made for different capture files (digest or file count differs)")
    return {"capture_json_sha256": actual, "capture_json_file_count": len(files),
            "recorded_at_unix": recorded if seconds is not None else None}


def check_live_summary(path: str, gaps: list[str], now: Optional[float] = None) -> dict:
    """Validate the sanitized current-state summary written by the approved read-only capture."""
    p = Path(path)
    if p.is_dir():
        p = p / "current-state-summary.json"
    report = json.loads(p.read_text(encoding="utf-8"))
    summary = report.get("summary", report)
    receipt = p.parent / RECEIPT_NAME
    info = {"summary_path": str(p), "summary_sha256": sha256_file(p), "summary": summary,
            "receipt_sha256": sha256_file(receipt) if receipt.is_file() else None, "receipt": None}
    if not receipt.is_file():
        gaps.append("no sanitized capture receipt (capture-receipt.json) beside the state summary: incomplete run")
    else:
        info["receipt"] = check_capture_receipt(receipt, gaps, now)
    seconds = _timestamp_seconds(summary.get("latest_device_timestamp"))
    if seconds is None:
        gaps.append("live state has no valid device timestamp")
    else:
        age = (now or time.time()) - seconds
        info["age_seconds"] = round(age, 1)
        if age < -CLOCK_SKEW_S:
            gaps.append("live-state device timestamp is in the future")
        elif age > LIVE_MAX_AGE_S:
            gaps.append(f"live-state summary is {age / 60:.0f} min old (stale; limit {LIVE_MAX_AGE_S // 60} min)")
    if summary.get("device_timestamp_regressions"):
        gaps.append(f"device timestamp regressions: {summary['device_timestamp_regressions']}")
    op, ams, hms = summary.get("operational") or {}, summary.get("ams") or {}, summary.get("hms") or {}
    if not op.get("temperatures_present"):
        gaps.append("live state lacks nozzle/bed/chamber temperatures")
    state = str(op.get("state") or "").upper()
    if state in BUSY_STATES:
        gaps.append(f"printer is busy (state {op.get('state')})")
    elif state not in IDLE_STATES:
        gaps.append(f"printer state {op.get('state')!r} is not a known idle state ({', '.join(sorted(IDLE_STATES))})")
    if op.get("print_error"):
        gaps.append(f"printer reports print_error {op.get('print_error')}")
    if not ams.get("route_present") or not ams.get("tray_count"):
        gaps.append("AMS routes/trays not present in the live state")
    if not isinstance(hms.get("active_item_count"), int):
        gaps.append("live state lacks the active HMS item count")
    elif hms["active_item_count"]:
        gaps.append(f"{hms['active_item_count']} active HMS item(s) must be reviewed")
        if not hms.get("all_items_decoded_unambiguously"):
            gaps.append("HMS items are not uniquely decoded by the catalog")
    return info


def check_approval_bundle(path: str, artifact_sha: str, gaps: list[str]) -> dict:
    """The bundle counts only if its manifest loads and its ``artifact_sha256`` is this artifact's hash."""
    p = Path(path)
    try:
        manifest = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        manifest = exc
    if not isinstance(manifest, dict):
        gaps.append(f"approval-bundle manifest {path!r} is missing or unreadable")
        return {"path": str(p), "sha256": None, "artifact_sha256": None}
    info = {"path": str(p.resolve()), "sha256": sha256_file(p), "approval_id": manifest.get("approval_id"),
            "artifact_sha256": manifest.get("artifact_sha256"), "artifact_valid": manifest.get("artifact_valid"),
            "presentation": manifest.get("presentation")}
    if manifest.get("artifact_sha256") != artifact_sha:
        gaps.append("approval bundle was made for a different artifact hash (evidence is stale)")
    if manifest.get("artifact_valid") is not True:
        gaps.append("approval bundle reports the artifact as invalid")
    if manifest.get("artifact_unchanged_during_evidence_generation") is not True:
        gaps.append("artifact changed while the approval bundle was generated")
    return info


def build_preflight(
    artifact: str,
    job_contract: dict,
    out_dir: str,
    *,
    ladder: Optional[dict] = None,
    slice_result: Optional[dict] = None,
    approval_bundle_manifest: Optional[str] = None,
    live_summary: Optional[str] = None,
    physical_confirmations: Optional[dict] = None,
    component_bom: Optional[list] = None,
) -> dict:
    rec = source_record(artifact)
    gaps: list[str] = []
    for field in JOB_FIELDS:
        if not job_contract.get(field):
            gaps.append(f"job contract field missing: {field}")
    package = None
    if str(artifact).endswith((".gcode.3mf", ".gcode")):
        from ..gcode.evidence import inspect_package
        result_json = (slice_result or {}).get("result_path")
        insp = inspect_package(Path(artifact), result_json if result_json and Path(result_json).is_file() else None)
        g = insp["gcode"]
        package = {"valid": insp["valid"], "total_layers": g.get("total_layers"), "tools": g.get("tools"),
                   "tool_change_count": g.get("tool_change_count"), "tool_sequence": g.get("tool_sequence"),
                   "slice_result": insp.get("slice_result")}
        if not insp["valid"]:
            gaps.append("the artifact package fails integrity/settings/slice checks")
        if not insp.get("slice_result"):
            gaps.append("time, mass and per-filament use are unrecorded (no result.json bound to this package)")
    else:
        gaps.append("the artifact is not a sliced .gcode.3mf package: tool sequence, time and mass are unknown")
    check_filament_mapping(job_contract.get("filament_mapping"), None if package is None else package["tools"], gaps)
    if ladder is None:
        gaps.append("verification ladder has not been run for this artifact")
    else:
        if ladder.get("status") == "incomplete":
            gaps.append(f"the ladder run did not finish (stopped at {ladder.get('stage')}): its record is a checkpoint")
        if not ladder.get("source"):
            gaps.append("ladder evidence was not produced for this artifact hash (its source was never recorded)")
        elif ladder["source"]["sha256"] != rec["sha256"]:
            gaps.append("ladder evidence was produced for a different artifact hash (evidence is stale)")
        for lv in ladder["levels_failed"]:
            gaps.append(f"ladder level failed: {lv}")
        for lv in ladder["levels_need_judgment"] + ladder["levels_partial_or_not_run"]:
            gaps.append(f"ladder level not closed: {lv}")
    if slice_result is None or not slice_result.get("ok"):
        gaps.append("no successful isolated native slice recorded")
    else:
        produced = [f for f in slice_result.get("gcode_files", []) if Path(f).is_file()]
        if rec["sha256"] not in {sha256_file(Path(f)) for f in produced}:
            gaps.append("the recorded native slice did not produce this exact artifact (hash not among its outputs)")
        if slice_result.get("warnings"):
            gaps.append("native slice warnings must be reviewed: " + "; ".join(map(str, slice_result["warnings"])))
    bundle = None
    if approval_bundle_manifest is None:
        gaps.append("no approval-bundle manifest (hash-bound native views) recorded")
    else:
        bundle = check_approval_bundle(approval_bundle_manifest, rec["sha256"], gaps)

    live = None
    if live_summary:
        live = check_live_summary(live_summary, gaps)
    else:
        gaps.append("no approved read-only capture summary recorded")

    confirmations = physical_confirmations or {}
    for fact in PHYSICAL_FACTS:
        if confirmations.get(fact) is not True:
            gaps.append(f"physical confirmation missing: {fact}")

    record = {
        "schema_version": 3,
        "verdict": VERDICT,
        "authorization": "non-authorizing-preflight-only",
        "artifact": rec,
        "job_contract": job_contract,
        "component_bom": component_bom or [],
        "ladder_summary": None if ladder is None else {
            "status": ladder.get("status"),
            "levels_passed": ladder["levels_passed"], "levels_failed": ladder["levels_failed"],
            "levels_need_judgment": ladder["levels_need_judgment"],
            "levels_partial_or_not_run": ladder["levels_partial_or_not_run"],
            "evidence_statement": ladder["evidence_statement"]},
        "package": package,
        "native_slice": slice_result,
        "approval_bundle": bundle,
        "live_state_summary": live,
        "physical_confirmations": confirmations,
        "unresolved_gaps": gaps,
        "transport_blockers": PROTECTED_BLOCKERS,
        "must_not_claim": ["ready", "submitted", "printing", "first layer passed"],
    }
    leaks = scan_for_secrets(record)
    if leaks:
        raise SecretLeak("refusing to write a record containing credential-like fields: " + ", ".join(leaks))
    emit_json(record, Path(out_dir) / "preflight-record.json")
    return record


def handoff_text(record: dict) -> str:
    lines = [record["verdict"], "", f"Artifact SHA-256: {record['artifact']['sha256']}",
             "Transport blockers (cannot be closed by this workflow):"]
    lines += [f"  - {b}" for b in record["transport_blockers"]]
    lines += ["Unresolved gaps:"] + ([f"  - {g}" for g in record["unresolved_gaps"]] or ["  (none recorded)"])
    return "\n".join(lines)


def refuse_submit() -> None:
    from ..live.live import QUARANTINE_REASON
    raise PermissionError("print submission refused. " + QUARANTINE_REASON)
