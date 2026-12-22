"""Preflight record checks bound to the real capture summary schema, bundle/slice hashes and filament mapping."""

import hashlib
import io
from unittest import mock
import json
import math
import subprocess
import sys
import time
import unittest
from pathlib import Path

from p3d.gcode import evidence as gev
from p3d.live import live
from p3d.live.gates import Quarantined, READONLY_PHRASE, light_phrase
from p3d.cli import main
from p3d.preflight import record as pf
from tests.helpers import temp_dir, write_gcode_3mf


def fixture_digest(files):
    """Independent implementation of the filename, length, contents framing."""
    concatenate = bytearray()
    for path in sorted(files):
        content = path.read_bytes()
        concatenate.extend(path.name.encode() + bytes(1) + str(len(content)).encode() + bytes(1) + content)
    return hashlib.sha256(concatenate).hexdigest()


def write_receipt(cap, **overrides):
    """Write a synthetic schema-1 receipt for local JSON files."""
    files = sorted(p for p in cap.glob("*.json") if p.name != "capture-receipt.json")
    receipt = {"schema_version": 1, "recorded_at_unix": int(time.time()), "read_only": True,
               "printer_security_state_mutation_requested": False, "saved_signed_in_session_loaded": True,
               "selected_printer_state_confirmed": True, "studio_running_readonly_diagnostic": False,
               "private_plugin_state_writes": 0, "credentials_or_access_codes_retained": False,
               "nozzle_mapping_requested": False, "nozzle_mapping_response_expected": False,
               "fresh_agent_action": False, "cloud_first_device_cert": False, "two_agent_trust": False,
               "monitor_seconds_requested": 0, "monitor_until_layer_requested": 0,
               "capture_json_sha256_before_receipt": fixture_digest(files),
               "capture_json_file_count_before_receipt": len(files)}
    receipt.update(overrides)
    (cap / "capture-receipt.json").write_text(json.dumps(receipt))


def telemetry(t_ms, **extra):
    state = {"t_utc": t_ms, "gcode_state": "IDLE", "print_error": 0, "bed_temper": 25, "bed_target_temper": 0,
             "nozzle_temper": 26, "nozzle_target_temper": 0,
             "ams": {"tray_now": "255", "tray_pre": "255", "tray_tar": "255",
                     "ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}, {"id": "1", "tray_type": "PLA"}]}]}}
    state.update(extra)
    return {"print": state}


class PreflightEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def capture(self, age_s=30, **extra):
        cap = self.tmp / f"cap{age_s}{len(extra)}"
        cap.mkdir()
        now_ms = int((time.time() - age_s) * 1000)
        (cap / "cloud-0001.json").write_text(json.dumps(telemetry(now_ms, **extra)))
        proc = subprocess.run([sys.executable, "-m", "p3d", "live-state", str(cap), "--output",
                               str(cap / "current-state-summary.json")], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        write_receipt(cap)
        return cap

    def live_gaps(self, cap):
        gaps = []
        pf.check_live_summary(str(cap), gaps)
        return " | ".join(gaps)

    def test_no_transport_even_with_approval(self):
        with mock.patch("subprocess.Popen") as child, mock.patch("socket.socket") as sock, \
                mock.patch("sys.stderr", new_callable=io.StringIO):
            for action in ("readonly", "light", "light-fixture-test", "camera",
                           "nozzle-map", "submit", "control"):
                phrase = light_phrase("on") if action == "light" else READONLY_PHRASE
                with self.subTest(action=action):
                    self.assertEqual(main(["live", action, "on", "--approval", phrase]), 69)
            self.assertEqual(main(["print"]), 69)
            with self.assertRaises(Quarantined):
                live.readonly_capture(str(self.tmp / "unused"), approval=READONLY_PHRASE)
            with self.assertRaises(Quarantined):
                live.light("on", approval=light_phrase("on"))
            with self.assertRaises(Quarantined):
                live.light_fixture_test()
            child.assert_not_called()
            sock.assert_not_called()

    def test_fresh_idle_capture_has_no_live_gaps(self):
        gaps = []
        info = pf.check_live_summary(str(self.capture()), gaps)
        self.assertEqual(gaps, [])
        self.assertLess(info["age_seconds"], 120)

    def test_stale_busy_hms_and_missing_receipt_are_gaps(self):
        cap = self.capture(age_s=3600, gcode_state="RUNNING",
                           hms=[{"attr": 0x07008000, "code": 0x00020001}])
        (cap / "capture-receipt.json").unlink()
        gaps = []
        pf.check_live_summary(str(cap / "current-state-summary.json"), gaps)
        text = " | ".join(gaps)
        for needle in ("stale", "busy", "HMS", "capture receipt"):
            self.assertIn(needle, text)

    def test_receipt_must_parse_as_a_read_only_receipt(self):
        cap = self.capture()
        (cap / "capture-receipt.json").write_text("{}")
        self.assertIn("not a schema-1 read-only capture receipt", self.live_gaps(cap))
        (cap / "capture-receipt.json").write_text("not json")
        self.assertIn("capture receipt is unreadable", self.live_gaps(cap))
        write_receipt(cap, read_only=False, credentials_or_access_codes_retained=True)
        self.assertIn("read_only, credentials_or_access_codes_retained", self.live_gaps(cap))
        # read-only, but with a protected operation requested (the builder allows nozzle mapping beside it)
        write_receipt(cap, nozzle_mapping_requested=True, nozzle_mapping_response_expected=True)
        self.assertIn("nozzle_mapping_requested, nozzle_mapping_response_expected", self.live_gaps(cap))
        write_receipt(cap, fresh_agent_action=True, two_agent_trust=True)
        self.assertIn("fresh_agent_action, two_agent_trust", self.live_gaps(cap))
        write_receipt(cap, monitor_seconds_requested=60, monitor_until_layer_requested=3)   # a monitored capture
        self.assertIn("monitor_seconds_requested, monitor_until_layer_requested", self.live_gaps(cap))
        for stamp in (int(time.time()) + 3600, "soon", None):
            write_receipt(cap, recorded_at_unix=stamp)
            self.assertRegex(self.live_gaps(cap), "receipt (timestamp is in the future|has no valid recorded_at_unix)")
        write_receipt(cap, recorded_at_unix=int(time.time()) - 3600)
        self.assertIn("capture receipt is 60 min old", self.live_gaps(cap))

    def test_receipt_is_bound_to_the_capture_files(self):
        cap = self.capture()
        self.assertEqual(self.live_gaps(cap), "")
        (cap / "cloud-0002.json").write_text(json.dumps(telemetry(int(time.time() * 1000))))
        self.assertIn("made for different capture files", self.live_gaps(cap))
        (cap / "cloud-0002.json").unlink()
        write_receipt(cap, capture_json_file_count_before_receipt=5)
        self.assertIn("made for different capture files", self.live_gaps(cap))
        write_receipt(cap, capture_json_sha256_before_receipt="zz")
        self.assertIn("lacks the capture digest", self.live_gaps(cap))
        other = self.capture(age_s=31)
        (cap / "capture-receipt.json").write_bytes((other / "capture-receipt.json").read_bytes())
        self.assertIn("made for different capture files", self.live_gaps(cap))

    def test_unknown_state_and_bad_device_timestamps_are_gaps(self):
        self.assertIn("printer state 'OFFLINE' is not a known idle state", self.live_gaps(self.capture(
            gcode_state="OFFLINE")))
        self.assertIn("printer state None is not a known idle state", self.live_gaps(self.capture(
            age_s=29, gcode_state=None)))
        self.assertIn("device timestamp is in the future", self.live_gaps(self.capture(age_s=-3600)))
        for bad in (math.nan, math.inf, True, "1"):
            path = self.tmp / "summary.json"
            path.write_text(json.dumps({"summary": {"latest_device_timestamp": bad}}))
            gaps = []
            pf.check_live_summary(str(path), gaps)
            self.assertIn("live state has no valid device timestamp", gaps)

    def _bundle(self, sha, valid=True):
        path = self.tmp / "bundle-manifest.json"
        path.write_text(json.dumps({"approval_id": sha[:16], "artifact_sha256": sha, "artifact_valid": valid,
                                    "artifact_unchanged_during_evidence_generation": True}))
        return str(path)

    def test_bundle_and_slice_are_bound_to_the_artifact(self):
        out = self.tmp / "slice"
        out.mkdir()
        art = write_gcode_3mf(out / "plate_1.gcode.3mf")
        (out / "result.json").write_text(json.dumps({"return_code": 0, "error_string": "Success.", "sliced_plates": [
            {"total_predication": 100, "filaments": [{"id": 1, "used_g": 3.2}]}]}))
        sha = gev.sha256(art)
        slice_ok = {"ok": True, "gcode_files": [str(art)], "warnings": [], "result_path": str(out / "result.json")}
        mapping = [{"logical_filament": 1, "source": "AMS1-A1", "material_profile": "Bambu PLA Basic", "color": "#FFFFFF"}]
        job = {"filament_mapping": mapping}
        rec = pf.build_preflight(str(art), job, str(self.tmp / "o"), slice_result=slice_ok,
                                 approval_bundle_manifest=self._bundle(sha))
        gaps = " | ".join(rec["unresolved_gaps"])
        self.assertNotIn("different artifact hash", gaps)
        self.assertNotIn("did not produce this exact artifact", gaps)
        self.assertEqual(rec["package"]["slice_result"]["total_seconds"], 100)
        other = write_gcode_3mf(self.tmp / "other.gcode.3mf", gcode=gev.__doc__ or "; x\n")
        rec = pf.build_preflight(str(other), job, str(self.tmp / "o2"), slice_result=slice_ok,
                                 approval_bundle_manifest=self._bundle(sha))
        gaps = " | ".join(rec["unresolved_gaps"])
        self.assertIn("approval bundle was made for a different artifact hash", gaps)
        self.assertIn("did not produce this exact artifact", gaps)

    def test_filament_mapping_rules(self):
        gaps = []
        pf.check_filament_mapping([
            {"logical_filament": 1, "source": "AMS1-A1", "material_profile": "PLA", "color": "#FFF"},
            {"logical_filament": 1, "source": "AMS1-A2", "material_profile": "PLA", "color": "#FFF"},
            {"logical_filament": 2, "source": "EXT"}], [0, 1, 4], gaps)
        text = " | ".join(gaps)
        self.assertIn("exactly one is required", text)
        self.assertIn("lacks material_profile, color", text)
        self.assertIn("tool(s) [1, 4]", text)        # slot 2 (tool 1) has only an incomplete row

    def test_filament_slots_are_tools_plus_one(self):
        # one-based slots, as build-3mf numbers them: G-code tool T<n> is filament slot n + 1, one convention only
        row = {"logical_filament": 1, "source": "AMS1-A1", "material_profile": "PLA", "color": "#FFFFFF"}
        gaps = []
        pf.check_filament_mapping([row], [0, 1], gaps)
        self.assertEqual(gaps, ["G-code activates tool(s) [1] with no filament_mapping entry"])
        gaps = []
        pf.check_filament_mapping([row, {**row, "logical_filament": "2", "source": "AMS1-A2"}], [0, 1], gaps)
        self.assertEqual(gaps, [])
        gaps = []
        pf.check_filament_mapping([{**row, "logical_filament": 0}, {**row, "logical_filament": 1.5}], None, gaps)
        self.assertEqual(len(gaps), 2)
        self.assertIn("filament_mapping[0] logical_filament 0 is not a slot number (1, 2, ...)", gaps)

    def test_conflicting_duplicate_rows_are_gaps(self):
        row = {"logical_filament": 1, "source": "AMS1-A1", "material_profile": "PLA", "color": "#FFFFFF"}
        gaps = []
        pf.check_filament_mapping([row, dict(row)], [0], gaps)               # an exact repeat is harmless
        self.assertEqual(gaps, [])
        pf.check_filament_mapping([row, {**row, "material_profile": "PETG"}], [0], gaps)
        self.assertIn("logical filament 1 is mapped 2 different ways", " | ".join(gaps))
        gaps = []
        pf.check_filament_mapping([row, {**row, "logical_filament": 2, "color": "#000000"}], [0, 1], gaps)
        self.assertEqual(len(gaps), 1)
        self.assertIn("source 'AMS1-A1' is given 2 different materials/colours", gaps[0])

    def test_job_contract_requires_request_and_mapping(self):
        rec = pf.build_preflight(str(write_gcode_3mf(self.tmp / "a.gcode.3mf")), {}, str(self.tmp / "o"))
        gaps = " | ".join(rec["unresolved_gaps"])
        self.assertIn("original_request", gaps)
        self.assertIn("filament_mapping", gaps)


if __name__ == "__main__":
    unittest.main()
