#!/usr/bin/env python3
"""Deterministic UI-free final gate for a Bambu print preflight record."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BLOCKED_EXIT = 2
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def load_json_object(path: Path, label: str, blockers: List[str]) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        blockers.append(f"{label} is not valid JSON: {error}")
        return {}
    if not isinstance(value, dict):
        blockers.append(f"{label} root must be an object")
        return {}
    return value


def parse_time(value: Any, field: str, blockers: List[str]) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        blockers.append(f"{field} must be a non-empty ISO-8601 timestamp")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        blockers.append(f"{field} is not a valid ISO-8601 timestamp")
        return None
    if parsed.tzinfo is None:
        blockers.append(f"{field} must include a timezone offset")
        return None
    return parsed.astimezone(timezone.utc)


def require_true(container: Dict[str, Any], field: str, prefix: str, blockers: List[str]) -> None:
    if container.get(field) is not True:
        blockers.append(f"{prefix}.{field} is not verified true")


def require_nonempty(container: Dict[str, Any], field: str, prefix: str, blockers: List[str]) -> None:
    value = container.get(field)
    if not isinstance(value, str) or not value.strip():
        blockers.append(f"{prefix}.{field} must be a non-empty string")


def require_list(container: Dict[str, Any], field: str, prefix: str, blockers: List[str]) -> List[Any]:
    value = container.get(field)
    if not isinstance(value, list):
        blockers.append(f"{prefix}.{field} must be a list")
        return []
    return value


def check_freshness(
    observed: Optional[datetime], field: str, now: datetime, max_age_seconds: int, blockers: List[str]
) -> None:
    if observed is None:
        return
    age = (now - observed).total_seconds()
    if age < -15:
        blockers.append(f"{field} is more than 15 seconds in the future")
    elif age > max_age_seconds:
        blockers.append(f"{field} is stale ({int(age)}s old; maximum {max_age_seconds}s)")


def validate_packet(
    packet: Dict[str, Any], mode: str, max_age_seconds: int, now: datetime
) -> Tuple[List[str], Dict[str, Any]]:
    blockers: List[str] = []
    summary: Dict[str, Any] = {"mode": mode, "authorization": "non-authorizing-preflight-only"}
    if mode == "submit":
        blockers.append(
            "UI-free protected nozzle mapping, camera, and submission transport are currently unavailable"
        )

    if packet.get("schema_version") != 2:
        blockers.append("schema_version must equal 2")

    artifact = packet.get("artifact")
    if not isinstance(artifact, dict):
        blockers.append("artifact must be an object")
        artifact = {}

    path_value = artifact.get("path")
    artifact_path: Optional[Path] = None
    if not isinstance(path_value, str) or not path_value:
        blockers.append("artifact.path must be a non-empty absolute path")
    else:
        artifact_path = Path(path_value)
        if not artifact_path.is_absolute():
            blockers.append("artifact.path must be absolute")
        elif not artifact_path.is_file():
            blockers.append("artifact.path does not identify a readable file")

    expected_hash = artifact.get("sha256")
    if not isinstance(expected_hash, str) or not HEX64.fullmatch(expected_hash):
        blockers.append("artifact.sha256 must be 64 lowercase hexadecimal characters")
    elif artifact_path is not None and artifact_path.is_file():
        actual_hash = sha256_file(artifact_path)
        summary["artifact_sha256"] = actual_hash
        if actual_hash != expected_hash:
            blockers.append("artifact file SHA-256 changed after the evidence record was made")

    require_true(artifact, "native_slice_success", "artifact", blockers)
    require_true(artifact, "toolpath_reviewed", "artifact", blockers)
    require_true(artifact, "bed_contact_per_volume_reviewed", "artifact", blockers)
    require_true(artifact, "orientation_path_complexity_reviewed", "artifact", blockers)
    require_true(artifact, "effective_settings_verified", "artifact", blockers)
    require_true(artifact, "creator_process_control_reviewed", "artifact", blockers)
    require_true(artifact, "critical_support_paths_reviewed", "artifact", blockers)
    require_true(artifact, "transition_overhead_reviewed", "artifact", blockers)
    support_blockers = require_list(
        artifact, "critical_support_blockers", "artifact", blockers
    )
    if support_blockers:
        blockers.append("artifact.critical_support_blockers is not empty")
    warnings = require_list(artifact, "blocking_warnings", "artifact", blockers)
    if warnings:
        blockers.append("artifact.blocking_warnings is not empty")

    job = packet.get("job")
    if not isinstance(job, dict):
        blockers.append("job must be an object")
        job = {}
    require_nonempty(job, "selected_printer", "job", blockers)
    require_nonempty(job, "selected_plate_profile", "job", blockers)
    plate_index = job.get("plate_index")
    if type(plate_index) is not int or plate_index < 1:
        blockers.append("job.plate_index must be a positive integer")
    estimated_time = job.get("estimated_time_seconds")
    if not isinstance(estimated_time, (int, float)) or isinstance(estimated_time, bool) or estimated_time <= 0:
        blockers.append("job.estimated_time_seconds must be a positive number")

    print_manifest: Dict[str, Any] = {}
    manifest_path_value = job.get("print_manifest_path")
    manifest_path: Optional[Path] = None
    if not isinstance(manifest_path_value, str) or not manifest_path_value:
        blockers.append("job.print_manifest_path must be a non-empty absolute path")
    else:
        manifest_path = Path(manifest_path_value)
        if not manifest_path.is_absolute():
            blockers.append("job.print_manifest_path must be absolute")
        elif not manifest_path.is_file():
            blockers.append("job.print_manifest_path does not identify a readable file")
        else:
            manifest_file_hash = sha256_file(manifest_path)
            summary["print_manifest_file_sha256"] = manifest_file_hash
            supplied_file_hash = job.get("print_manifest_file_sha256")
            if not isinstance(supplied_file_hash, str) or not HEX64.fullmatch(supplied_file_hash):
                blockers.append("job.print_manifest_file_sha256 must be 64 lowercase hexadecimal characters")
            elif supplied_file_hash != manifest_file_hash:
                blockers.append("print manifest file changed after the evidence record was made")
            print_manifest = load_json_object(manifest_path, "print manifest", blockers)
    if print_manifest:
        if print_manifest.get("schema_version") != 1 or print_manifest.get("non_authorizing") is not True:
            blockers.append("print manifest schema or non-authorizing flag is invalid")
        supplied_manifest_hash = print_manifest.get("manifest_sha256")
        without_hash = dict(print_manifest)
        without_hash.pop("manifest_sha256", None)
        if (not isinstance(supplied_manifest_hash, str) or not HEX64.fullmatch(supplied_manifest_hash)
                or canonical_sha256(without_hash) != supplied_manifest_hash):
            blockers.append("print manifest self-hash is invalid")
        manifest_artifact = print_manifest.get("artifact")
        if not isinstance(manifest_artifact, dict):
            blockers.append("print manifest artifact block is malformed")
        else:
            if manifest_artifact.get("sha256") != expected_hash:
                blockers.append("print manifest artifact hash differs from the preflight artifact")
            if manifest_artifact.get("plate_index") != plate_index:
                blockers.append("print manifest plate differs from job.plate_index")
        expires = print_manifest.get("expires_at_unix")
        if type(expires) is not int or expires <= int(now.timestamp()):
            blockers.append("print manifest is expired or has an invalid expiry")
        approval = print_manifest.get("approval")
        if (not isinstance(approval, dict)
                or approval.get("id") != job.get("print_manifest_approval_id")
                or approval.get("required_phrase") != f"APPROVE BAMBU PRINT {approval.get('id')}"):
            blockers.append("print manifest approval binding differs from the preflight record")
    if mode == "submit":
        require_true(job, "print_manifest_rechecked", "job", blockers)

    device = packet.get("device")
    if not isinstance(device, dict):
        blockers.append("device must be an object")
        device = {}
    observed_at = parse_time(
        device.get("readonly_capture_observed_at"), "device.readonly_capture_observed_at", blockers
    )
    camera_at = parse_time(device.get("camera_observed_at"), "device.camera_observed_at", blockers)
    ams_at = parse_time(
        device.get("ams_telemetry_observed_at"), "device.ams_telemetry_observed_at", blockers
    )
    check_freshness(
        observed_at, "device.readonly_capture_observed_at", now, max_age_seconds, blockers
    )
    check_freshness(camera_at, "device.camera_observed_at", now, max_age_seconds, blockers)
    check_freshness(ams_at, "device.ams_telemetry_observed_at", now, max_age_seconds, blockers)

    require_true(device, "readonly_capture_verified", "device", blockers)
    require_true(device, "ams_telemetry_reviewed", "device", blockers)
    require_true(device, "saved_signed_in_session_loaded", "device", blockers)
    require_true(device, "connected", "device", blockers)
    if str(device.get("state", "")).strip().lower() != "idle":
        blockers.append("device.state must be exactly idle")
    hms_errors = require_list(device, "hms_errors", "device", blockers)
    if hms_errors:
        blockers.append("device.hms_errors is not empty")
    for field in (
        "hardware_condition_ok",
        "camera_full_plate_visible",
        "bed_clear",
        "plate_present_and_seated",
        "surface_ready",
        "motion_envelope_clear",
        "waste_path_clear",
        "plate_matches_job",
        "installed_nozzles_match",
        "preflight_checks_enabled",
    ):
        require_true(device, field, "device", blockers)

    manifest_capture = print_manifest.get("capture") if isinstance(print_manifest, dict) else None
    manifest_printer = print_manifest.get("printer") if isinstance(print_manifest, dict) else None
    capture_sha = device.get("readonly_capture_sha256")
    if not isinstance(capture_sha, str) or not HEX64.fullmatch(capture_sha):
        blockers.append("device.readonly_capture_sha256 must be 64 lowercase hexadecimal characters")
    elif not isinstance(manifest_capture, dict) or manifest_capture.get("sha256") != capture_sha:
        blockers.append("device read-only capture does not match the print manifest")

    camera_receipt_path_value = device.get("camera_receipt_path")
    camera_receipt_path: Optional[Path] = None
    camera_receipt: Dict[str, Any] = {}
    if not isinstance(camera_receipt_path_value, str) or not camera_receipt_path_value:
        blockers.append("device.camera_receipt_path must be a non-empty absolute path")
    else:
        camera_receipt_path = Path(camera_receipt_path_value)
        if not camera_receipt_path.is_absolute():
            blockers.append("device.camera_receipt_path must be absolute")
        elif not camera_receipt_path.is_file():
            blockers.append("device.camera_receipt_path does not identify a readable file")
        else:
            actual_receipt_hash = sha256_file(camera_receipt_path)
            summary["camera_receipt_sha256"] = actual_receipt_hash
            supplied_receipt_hash = device.get("camera_receipt_sha256")
            if not isinstance(supplied_receipt_hash, str) or not HEX64.fullmatch(supplied_receipt_hash):
                blockers.append("device.camera_receipt_sha256 must be 64 lowercase hexadecimal characters")
            elif supplied_receipt_hash != actual_receipt_hash:
                blockers.append("camera receipt changed after the evidence record was made")
            camera_receipt = load_json_object(camera_receipt_path, "camera receipt", blockers)
    if camera_receipt:
        if (camera_receipt.get("schema_version") != 1
                or camera_receipt.get("frame_acquired") is not True
                or camera_receipt.get("studio_process_dependency") is not False
                or camera_receipt.get("private_token_artifacts_retained") is not False):
            blockers.append("camera receipt lacks a valid standalone private frame result")
        if camera_receipt.get("readonly_capture_sha256") != capture_sha:
            blockers.append("camera receipt does not match the read-only capture")
        if (not isinstance(manifest_printer, dict)
                or camera_receipt.get("printer_id_sha256") != manifest_printer.get("id_sha256")):
            blockers.append("camera receipt and print manifest identify different printers")
        recorded_at = camera_receipt.get("recorded_at_unix")
        if type(recorded_at) is not int:
            blockers.append("camera receipt timestamp is invalid")
        else:
            age = now.timestamp() - recorded_at
            if age < -15 or age > max_age_seconds:
                blockers.append("camera receipt is stale or future-dated")
        frame = camera_receipt.get("frame")
        if not isinstance(frame, dict):
            blockers.append("camera receipt frame block is malformed")
        else:
            frame_path_value = frame.get("path")
            frame_path = Path(frame_path_value) if isinstance(frame_path_value, str) else None
            if frame_path is None or not frame_path.is_absolute() or not frame_path.is_file():
                blockers.append("camera receipt frame path is not a readable absolute file")
            elif frame.get("sha256") != sha256_file(frame_path):
                blockers.append("camera frame changed after acquisition")

    requirements = require_list(job, "filament_requirements", "job", blockers)
    mappings = require_list(packet, "filament_mappings", "packet", blockers)
    req_by_id: Dict[str, Dict[str, Any]] = {}
    for index, requirement in enumerate(requirements):
        prefix = f"job.filament_requirements[{index}]"
        if not isinstance(requirement, dict):
            blockers.append(f"{prefix} must be an object")
            continue
        logical_id = requirement.get("logical_id")
        if not isinstance(logical_id, str) or not logical_id.strip():
            blockers.append(f"{prefix}.logical_id must be a non-empty string")
            continue
        if logical_id in req_by_id:
            blockers.append(f"duplicate filament requirement logical_id {logical_id!r}")
        req_by_id[logical_id] = requirement
        require_nonempty(requirement, "material", prefix, blockers)
        require_nonempty(requirement, "profile", prefix, blockers)
        required_g = requirement.get("required_g")
        if not isinstance(required_g, (int, float)) or isinstance(required_g, bool) or required_g <= 0:
            blockers.append(f"{prefix}.required_g must be a positive number")
        if requirement.get("color_critical") is True:
            require_nonempty(requirement, "color", prefix, blockers)

    if not req_by_id:
        blockers.append("job.filament_requirements must contain at least one active filament")

    mapping_counts: Dict[str, int] = {}
    for index, mapping in enumerate(mappings):
        prefix = f"filament_mappings[{index}]"
        if not isinstance(mapping, dict):
            blockers.append(f"{prefix} must be an object")
            continue
        logical_id = mapping.get("logical_id")
        if not isinstance(logical_id, str) or not logical_id.strip():
            blockers.append(f"{prefix}.logical_id must be a non-empty string")
            continue
        mapping_counts[logical_id] = mapping_counts.get(logical_id, 0) + 1
        if logical_id not in req_by_id:
            blockers.append(f"{prefix} refers to unknown logical_id {logical_id!r}")
        for field in ("physical_source", "observed_material", "observed_profile", "observed_color"):
            require_nonempty(mapping, field, prefix, blockers)
        require_nonempty(mapping, "source_status", prefix, blockers)
        for field in (
            "path_available",
            "material_match",
            "profile_compatible",
            "nozzle_route_match",
            "remaining_sufficient",
            "condition_ok",
        ):
            require_true(mapping, field, prefix, blockers)
        requirement = req_by_id.get(logical_id, {})
        if requirement.get("color_critical") is True:
            require_true(mapping, "color_match", prefix, blockers)
        require_nonempty(mapping, "remaining_evidence", prefix, blockers)
        require_nonempty(mapping, "condition_evidence", prefix, blockers)
        require_nonempty(mapping, "usage_plan", prefix, blockers)

        auto_refill = mapping.get("auto_refill")
        if auto_refill is not None:
            refill_prefix = f"{prefix}.auto_refill"
            if not isinstance(auto_refill, dict):
                blockers.append(f"{refill_prefix} must be an object")
            else:
                used = auto_refill.get("used")
                consolidation = auto_refill.get("spool_consolidation")
                if not isinstance(used, bool):
                    blockers.append(f"{refill_prefix}.used must be a boolean")
                if not isinstance(consolidation, bool):
                    blockers.append(f"{refill_prefix}.spool_consolidation must be a boolean")
                if used is True:
                    for field in (
                        "group_verified",
                        "starting_source_verified",
                        "slicer_primary_mapping_verified",
                        "manifest_primary_mapping_verified",
                        "identical_match",
                        "combined_remaining_sufficient",
                    ):
                        require_true(auto_refill, field, refill_prefix, blockers)
                    require_nonempty(auto_refill, "primary_source", refill_prefix, blockers)
                    require_nonempty(auto_refill, "evidence", refill_prefix, blockers)
                    refill_sources = require_list(auto_refill, "refill_sources", refill_prefix, blockers)
                    if not refill_sources:
                        blockers.append(f"{refill_prefix}.refill_sources must contain at least one source")
                    for source_index, source in enumerate(refill_sources):
                        if not isinstance(source, str) or not source.strip():
                            blockers.append(
                                f"{refill_prefix}.refill_sources[{source_index}] must be a non-empty string"
                            )
                if consolidation is True:
                    if used is not True:
                        blockers.append(f"{refill_prefix}.spool_consolidation requires used true")
                        require_true(auto_refill, "starting_source_verified", refill_prefix, blockers)
                    require_true(auto_refill, "primary_is_partial", refill_prefix, blockers)

    for logical_id in req_by_id:
        count = mapping_counts.get(logical_id, 0)
        if count != 1:
            blockers.append(f"logical filament {logical_id!r} has {count} physical mappings; exactly one is required")

    if mode == "submit":
        authorization = packet.get("authorization")
        if not isinstance(authorization, dict):
            blockers.append("authorization must be an object in submit mode")
            authorization = {}
        require_true(authorization, "start_requested", "authorization", blockers)
        require_true(authorization, "print_card_presented", "authorization", blockers)
        require_true(authorization, "approval_view_presented", "authorization", blockers)
        require_true(authorization, "final_confirmation_received", "authorization", blockers)
        if authorization.get("settings_changed_after_authorization") is not False:
            blockers.append("authorization.settings_changed_after_authorization must be false")
        require_nonempty(authorization, "scope", "authorization", blockers)
        require_nonempty(authorization, "final_confirmation_scope", "authorization", blockers)
        if authorization.get("artifact_sha256") != expected_hash:
            blockers.append("authorization.artifact_sha256 does not match artifact.sha256")
        if authorization.get("approval_view_artifact_sha256") != expected_hash:
            blockers.append("authorization.approval_view_artifact_sha256 does not match artifact.sha256")

        approval_view_value = authorization.get("approval_view_path")
        approval_view_path: Optional[Path] = None
        if not isinstance(approval_view_value, str) or not approval_view_value:
            blockers.append("authorization.approval_view_path must be a non-empty absolute path")
        else:
            approval_view_path = Path(approval_view_value)
            if not approval_view_path.is_absolute():
                blockers.append("authorization.approval_view_path must be absolute")
            elif not approval_view_path.is_file():
                blockers.append("authorization.approval_view_path does not identify a readable file")

        approval_view_hash = authorization.get("approval_view_sha256")
        if not isinstance(approval_view_hash, str) or not HEX64.fullmatch(approval_view_hash):
            blockers.append("authorization.approval_view_sha256 must be 64 lowercase hexadecimal characters")
        elif approval_view_path is not None and approval_view_path.is_file():
            actual_view_hash = sha256_file(approval_view_path)
            summary["approval_view_sha256"] = actual_view_hash
            if actual_view_hash != approval_view_hash:
                blockers.append("approval-view file SHA-256 changed after final approval")

    summary["printer"] = job.get("selected_printer")
    summary["device_observed_at"] = device.get("readonly_capture_observed_at")
    summary["camera_observed_at"] = device.get("camera_observed_at")
    summary["logical_filaments"] = sorted(req_by_id)
    return blockers, summary


def make_self_test_packet(
    artifact: Path, now: datetime, print_manifest: Path, camera_receipt: Path,
    approval_id: str, capture_sha: str,
) -> Dict[str, Any]:
    digest = sha256_file(artifact)
    stamp = now.isoformat()
    return {
        "schema_version": 2,
        "artifact": {
            "path": str(artifact),
            "sha256": digest,
            "native_slice_success": True,
            "toolpath_reviewed": True,
            "bed_contact_per_volume_reviewed": True,
            "orientation_path_complexity_reviewed": True,
            "effective_settings_verified": True,
            "creator_process_control_reviewed": True,
            "critical_support_paths_reviewed": True,
            "transition_overhead_reviewed": True,
            "critical_support_blockers": [],
            "blocking_warnings": [],
        },
        "job": {
            "selected_printer": "Self-test printer",
            "selected_plate_profile": "Self-test plate",
            "plate_index": 1,
            "estimated_time_seconds": 60,
            "print_manifest_path": str(print_manifest),
            "print_manifest_file_sha256": sha256_file(print_manifest),
            "print_manifest_approval_id": approval_id,
            "print_manifest_rechecked": True,
            "filament_requirements": [
                {
                    "logical_id": "1",
                    "material": "PLA",
                    "profile": "PLA profile",
                    "color": "blue",
                    "color_critical": True,
                    "required_g": 1.0,
                }
            ],
        },
        "device": {
            "readonly_capture_observed_at": stamp,
            "readonly_capture_verified": True,
            "readonly_capture_sha256": capture_sha,
            "saved_signed_in_session_loaded": True,
            "connected": True,
            "state": "idle",
            "hms_errors": [],
            "hardware_condition_ok": True,
            "camera_observed_at": stamp,
            "camera_receipt_path": str(camera_receipt),
            "camera_receipt_sha256": sha256_file(camera_receipt),
            "ams_telemetry_observed_at": stamp,
            "ams_telemetry_reviewed": True,
            "camera_full_plate_visible": True,
            "bed_clear": True,
            "plate_present_and_seated": True,
            "surface_ready": True,
            "motion_envelope_clear": True,
            "waste_path_clear": True,
            "plate_matches_job": True,
            "installed_nozzles_match": True,
            "preflight_checks_enabled": True,
        },
        "filament_mappings": [
            {
                "logical_id": "1",
                "physical_source": "AMS A1",
                "observed_material": "PLA",
                "observed_profile": "PLA profile",
                "observed_color": "blue",
                "source_status": "partial",
                "path_available": True,
                "material_match": True,
                "profile_compatible": True,
                "color_match": True,
                "nozzle_route_match": True,
                "remaining_sufficient": True,
                "remaining_evidence": "self-test",
                "condition_ok": True,
                "condition_evidence": "self-test",
                "usage_plan": "consume partial AMS A1 first with AMS A2 refill",
                "auto_refill": {
                    "used": True,
                    "spool_consolidation": True,
                    "group_verified": True,
                    "primary_source": "AMS A1",
                    "refill_sources": ["AMS A2"],
                    "starting_source_verified": True,
                    "slicer_primary_mapping_verified": True,
                    "manifest_primary_mapping_verified": True,
                    "primary_is_partial": True,
                    "identical_match": True,
                    "combined_remaining_sufficient": True,
                    "evidence": "self-test",
                },
            }
        ],
        "authorization": {
            "start_requested": True,
            "artifact_sha256": digest,
            "scope": "self-test",
            "print_card_presented": True,
            "approval_view_presented": True,
            "approval_view_path": str(artifact),
            "approval_view_sha256": digest,
            "approval_view_artifact_sha256": digest,
            "final_confirmation_received": True,
            "final_confirmation_scope": "self-test post-view approval",
            "settings_changed_after_authorization": False,
        },
    }


def run_self_test() -> int:
    now = datetime.now(timezone.utc)
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="bambu-preflight-self-test-") as tmp:
        artifact = Path(tmp) / "test.3mf"
        artifact.write_bytes(b"deterministic test artifact\n")
        artifact_sha = sha256_file(artifact)
        capture_sha = "b" * 64
        printer_sha = "c" * 64
        approval_id = "d" * 20
        manifest_path = Path(tmp) / "print-manifest.json"
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "created_at_unix": int(now.timestamp()),
            "expires_at_unix": int(now.timestamp()) + 300,
            "non_authorizing": True,
            "artifact": {"sha256": artifact_sha, "plate_index": 1},
            "capture": {"sha256": capture_sha},
            "printer": {"id_sha256": printer_sha},
            "approval": {
                "id": approval_id,
                "required_phrase": f"APPROVE BAMBU PRINT {approval_id}",
                "meaning": "self-test",
            },
        }
        manifest["manifest_sha256"] = canonical_sha256(manifest)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        camera_receipt_path = Path(tmp) / "camera-receipt.json"
        camera_receipt_path.write_text(json.dumps({
            "schema_version": 1,
            "recorded_at_unix": int(now.timestamp()),
            "readonly_capture_sha256": capture_sha,
            "printer_id_sha256": printer_sha,
            "studio_process_dependency": False,
            "private_token_artifacts_retained": False,
            "frame_acquired": True,
            "frame": {"path": str(artifact), "sha256": artifact_sha},
        }), encoding="utf-8")
        valid = make_self_test_packet(
            artifact, now, manifest_path, camera_receipt_path, approval_id, capture_sha
        )

        cases = [("submit is globally quarantined", valid, "submit", False)]

        active = copy.deepcopy(valid)
        active["device"]["state"] = "printing"
        cases.append(("active printer blocks", active, "submit", False))

        occupied = copy.deepcopy(valid)
        occupied["device"]["bed_clear"] = False
        cases.append(("occupied bed blocks", occupied, "submit", False))

        unresolved_support = copy.deepcopy(valid)
        unresolved_support["artifact"]["critical_support_blockers"] = [
            "right hand depends on an unreviewed tall support"
        ]
        cases.append(("unresolved critical support blocks", unresolved_support, "submit", False))

        missing_creator_control = copy.deepcopy(valid)
        missing_creator_control["artifact"]["creator_process_control_reviewed"] = False
        cases.append(("unreviewed creator process blocks", missing_creator_control, "submit", False))

        missing_bed_contact = copy.deepcopy(valid)
        missing_bed_contact["artifact"]["bed_contact_per_volume_reviewed"] = False
        cases.append(("unreviewed per-volume bed contact blocks", missing_bed_contact, "submit", False))

        missing_path_complexity = copy.deepcopy(valid)
        missing_path_complexity["artifact"]["orientation_path_complexity_reviewed"] = False
        cases.append(("unreviewed orientation path complexity blocks", missing_path_complexity, "submit", False))

        settings_mismatch = copy.deepcopy(valid)
        settings_mismatch["artifact"]["effective_settings_verified"] = False
        cases.append(("unverified effective settings block", settings_mismatch, "submit", False))

        missing_transition_review = copy.deepcopy(valid)
        missing_transition_review["artifact"]["transition_overhead_reviewed"] = False
        cases.append(("unreviewed transition overhead blocks", missing_transition_review, "submit", False))

        stale = copy.deepcopy(valid)
        stale["device"]["camera_observed_at"] = (now - timedelta(minutes=10)).isoformat()
        cases.append(("stale camera blocks", stale, "submit", False))

        unverified_capture = copy.deepcopy(valid)
        unverified_capture["device"]["readonly_capture_verified"] = False
        cases.append(("unverified read-only capture blocks", unverified_capture, "submit", False))

        changed_manifest = copy.deepcopy(valid)
        changed_manifest["job"]["print_manifest_file_sha256"] = "0" * 64
        cases.append(("changed print manifest blocks", changed_manifest, "submit", False))

        missing_session = copy.deepcopy(valid)
        missing_session["device"]["saved_signed_in_session_loaded"] = False
        cases.append(("missing signed-in session evidence blocks", missing_session, "submit", False))

        missing_approval = copy.deepcopy(valid)
        missing_approval["authorization"]["final_confirmation_received"] = False
        cases.append(("missing post-view confirmation blocks", missing_approval, "submit", False))

        changed_view = copy.deepcopy(valid)
        changed_view["authorization"]["approval_view_sha256"] = "0" * 64
        cases.append(("changed approval view blocks", changed_view, "submit", False))

        bad_mapping = copy.deepcopy(valid)
        bad_mapping["filament_mappings"][0]["remaining_sufficient"] = False
        cases.append(("insufficient filament blocks", bad_mapping, "submit", False))

        mismatched_refill = copy.deepcopy(valid)
        mismatched_refill["filament_mappings"][0]["auto_refill"]["identical_match"] = False
        cases.append(("non-identical auto-refill blocks", mismatched_refill, "submit", False))

        wrong_starting_source = copy.deepcopy(valid)
        wrong_starting_source["filament_mappings"][0]["auto_refill"]["starting_source_verified"] = False
        cases.append(("unverified partial-first order blocks", wrong_starting_source, "submit", False))

        wrong_slicer_mapping = copy.deepcopy(valid)
        wrong_slicer_mapping["filament_mappings"][0]["auto_refill"]["slicer_primary_mapping_verified"] = False
        cases.append(("fuller spool selected during preparation blocks", wrong_slicer_mapping, "submit", False))

        wrong_manifest_mapping = copy.deepcopy(valid)
        wrong_manifest_mapping["filament_mappings"][0]["auto_refill"]["manifest_primary_mapping_verified"] = False
        cases.append(("unverified final manifest primary mapping blocks", wrong_manifest_mapping, "submit", False))

        for name, packet, mode, should_pass in cases:
            blockers, _ = validate_packet(packet, mode, 120, now)
            passed = not blockers
            ok = passed == should_pass
            results.append({"case": name, "ok": ok, "blockers": blockers})

    all_ok = all(item["ok"] for item in results)
    print(json.dumps({"status": "PASS" if all_ok else "FAIL", "cases": results}, indent=2))
    return 0 if all_ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", nargs="?", help="path to the preflight JSON record")
    parser.add_argument("--mode", choices=("check", "submit"), default="check")
    parser.add_argument("--max-device-age-seconds", type=int, default=120)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.record:
        parser.error("record is required unless --self-test is used")
    if args.max_device_age_seconds <= 0:
        parser.error("--max-device-age-seconds must be positive")

    record_path = Path(args.record)
    try:
        packet = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2))
        return 1
    if not isinstance(packet, dict):
        print(json.dumps({"status": "ERROR", "error": "top-level JSON value must be an object"}, indent=2))
        return 1

    now = datetime.now(timezone.utc)
    blockers, summary = validate_packet(packet, args.mode, args.max_device_age_seconds, now)
    result = {
        "status": "BLOCKED" if blockers else "PASS",
        "validated_at": now.isoformat(),
        **summary,
        "blockers": blockers,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return BLOCKED_EXIT if blockers else 0


if __name__ == "__main__":
    sys.exit(main())
