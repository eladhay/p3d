import json
import os
import stat
import unittest
from pathlib import Path
from unittest import mock

from p3d.cli import main as cli
from p3d.config import Config
from p3d.inventory.store import EXAMPLE, Inventory
from p3d.live import live
from p3d.live.gates import ApprovalDenied, Quarantined, light_phrase, obtain_approval
from p3d.mesh import io as mio
from p3d.preflight import record as pf
from p3d.tools import bambu_studio, openscad
from p3d.tools.base import ToolUnavailable
from p3d.verify import contract as ct
from p3d.verify.ladder import run_ladder
from tests.helpers import box, temp_dir, write_bambu_like_3mf, write_box_stl, write_gcode_3mf


class LadderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)

    def status(self, r):
        return {lv["level"]: lv["status"] for lv in r["levels"]}

    def test_honest_statuses_for_a_clean_model(self):
        r = run_ladder(str(write_box_stl(self.tmp / "b.stl")), str(self.tmp / "o"))
        s = self.status(r)
        self.assertEqual(s["freshness"], "passed")
        self.assertEqual(s["topology"], "passed")
        self.assertEqual(s["dimensions"], "partial")          # no contract: inner dims unverified
        self.assertEqual(s["fit_and_visuals"], "needs_judgment")  # never auto-passed
        self.assertEqual(s["native_application"], "not_run")
        self.assertIn("visual fit check", r["evidence_statement"])
        self.assertNotIn("collision", r["evidence_statement"].lower().replace("not", ""))

    def test_hash_mismatch_fails_freshness(self):
        r = run_ladder(str(write_box_stl(self.tmp / "b.stl")), str(self.tmp / "o"), expect_sha256="0" * 64, render=False)
        self.assertEqual(self.status(r)["freshness"], "failed")

    def test_open_mesh_fails_topology_and_provenance_is_classified(self):
        base = write_box_stl(self.tmp / "base.stl")
        m = box((10, 20, 30)); m.faces = m.faces[:-1]
        edited = self.tmp / "edited.stl"; mio.write_stl(m, edited)
        r = run_ladder(str(edited), str(self.tmp / "o"), before=str(base), render=False)
        self.assertEqual(self.status(r)["topology"], "failed")
        prov = [lv for lv in r["levels"] if lv["level"] == "topology"][0]["defect_provenance"]
        self.assertEqual(prov["boundary_edge_count"]["classification"], "edit-created")

    def test_contract_checks_and_unverified_items(self):
        contract = [
            {"name": "width", "kind": "extent_x", "expected": 10, "provenance": "nominal_cad", "tolerance": 0.01},
            {"name": "bore", "kind": "bore_diameter", "expected": 8, "provenance": "user_measured"},
        ]
        r = run_ladder(str(write_box_stl(self.tmp / "b.stl", (10, 20, 30))), str(self.tmp / "o"), contract_items=contract, render=False)
        lv = [x for x in r["levels"] if x["level"] == "dimensions"][0]
        self.assertEqual(lv["status"], "partial")
        self.assertEqual(len(lv["contract"]["unverified"]), 1)
        contract[0]["expected"] = 12
        r = run_ladder(str(write_box_stl(self.tmp / "c.stl", (10, 20, 30))), str(self.tmp / "o2"), contract_items=contract, render=False)
        self.assertEqual(self.status(r)["dimensions"], "failed")

    def test_contract_requires_provenance(self):
        problems = ct.validate_contract([{"name": "x", "kind": "extent_x", "expected": 1}])
        self.assertTrue(any("provenance" in p for p in problems))

    def test_floating_volume_without_support_fails_layer_behavior(self):
        no_support = "; layer num/total_layer_count: 1/1\n; FEATURE: Outer wall\nG1 X0 Y0 E0\nG1 X5 Y0 E1\n"
        g = write_gcode_3mf(self.tmp / "g.gcode.3mf", gcode=no_support)
        r = run_ladder(str(write_bambu_like_3mf(self.tmp / "a.3mf")), str(self.tmp / "o"), gcode=str(g), render=False)
        self.assertEqual(self.status(r)["layer_behavior"], "failed")

    def test_change_scope_archive_metadata_gate(self):
        a = write_bambu_like_3mf(self.tmp / "a.3mf"); b = write_bambu_like_3mf(self.tmp / "b.3mf")
        r = run_ladder(str(b), str(self.tmp / "o"), before=str(a), require_same_topology=True,
                       require_unchanged_metadata=True, render=False)
        self.assertEqual(self.status(r)["change_scope"], "passed")
        self.assertIn("settings preserved", r["evidence_statement"])

    def test_cli_verify_exit_code_and_record(self):
        out = self.tmp / "o"
        code = cli(["verify", str(write_box_stl(self.tmp / "b.stl")), "--out", str(out), "--no-render"])
        self.assertEqual(code, 0)
        self.assertTrue((out / "ladder.json").is_file())


class ToleranceTests(unittest.TestCase):
    def test_defaults_add_no_invented_compensation(self):
        r = ct.ToleranceStack(measured_mm=8.0, intended_clearance_mm=0.2, feature="hole").resolve()
        self.assertAlmostEqual(r["cad_dimension_mm"], 8.2)
        self.assertEqual(r["slicer_compensation_mm"], 0.0)

    def test_pin_shrinks_and_double_compensation_is_rejected(self):
        r = ct.ToleranceStack(measured_mm=8.0, intended_clearance_mm=0.2, feature="pin").resolve()
        self.assertAlmostEqual(r["cad_dimension_mm"], 7.8)
        both = ct.ToleranceStack(measured_mm=8.0, extras=[ct.Allowance("process_bias", 0.1, "cad"),
                                                          ct.Allowance("process_bias", 0.1, "slicer")]).resolve()
        self.assertTrue(any("double compensation" in p for p in both["problems"]))


class ToolGuardTests(unittest.TestCase):
    def cfg(self, **kw):
        c = Config.load(); c.workspace_root = str(temp_dir(self)); c.docker_bin = "/x/docker"
        for k, v in kw.items(): setattr(c, k, v)
        return c

    def test_openscad_container_is_locked_down_and_confined(self):
        c = self.cfg()
        cmd = openscad.container_command(["-o", "a.stl", "a.scad"], c.workspace_root, c, check_runtime=False)
        for flag in ("--network", "--read-only"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")
        self.assertIn(c.openscad_image, cmd)
        with self.assertRaises(ToolUnavailable) as ctx:
            openscad.container_command([], "/", c, check_runtime=False)
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_native_openscad_is_sandboxed_and_confined(self):
        c = self.cfg(openscad_bin="/usr/bin/openscad", sandbox="none")
        ws = c.workspace_root
        self.assertEqual(openscad.native_command(["x"], c, ws), ["/usr/bin/openscad", "x"])
        c.sandbox = "auto"
        with mock.patch("p3d.tools.sandbox.shutil.which", return_value="/usr/bin/bwrap"):
            cmd = openscad.native_command(["-o", "a.stl", "a.scad"], c, ws)
        self.assertEqual(cmd[0], "/usr/bin/bwrap")
        self.assertEqual(cmd[-4:], ["/usr/bin/openscad", "-o", "a.stl", "a.scad"])
        with self.assertRaises(ToolUnavailable):
            openscad.native_command(["x"], c, "/")
        with self.assertRaises(ToolUnavailable):
            openscad.native_command(["x"], self.cfg(openscad_bin=""), ws)

    def fake_studio(self):
        d = temp_dir(self); f = d / "fake"
        f.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$0.args\"\n"); f.chmod(0o700)
        return str(f)

    def test_studio_refuses_empty_invocation_in_both_runtimes(self):
        for runtime in ("native", "container"):
            c = self.cfg(bambu_studio_bin=self.fake_studio(), bambu_runtime=runtime)
            with self.assertRaises(ToolUnavailable) as e:
                bambu_studio.studio_command([], None, c)
            self.assertEqual(e.exception.exit_code, 64)

    def test_studio_uses_isolated_datadir(self):
        c = self.cfg(bambu_studio_bin=self.fake_studio(), bambu_runtime="native", sandbox="none")
        d = str(Path(c.workspace_root).resolve() / "work" / "datadir")
        cmd = bambu_studio.studio_command(["--info", "m.3mf"], d, c, cwd=c.workspace_root)
        self.assertEqual(cmd[cmd.index("--datadir") + 1], d)

    def test_slice_acceptance_rules(self):
        out = temp_dir(self)
        (out / "result.json").write_text(json.dumps({"return_code": 0, "error_string": "Success.",
                                                     "sliced_plates": [{"warning_message": "check it"}]}))
        (out / "plate_1.gcode").write_text(";")
        v = bambu_studio.validate_slice_output(str(out))
        self.assertTrue(v["ok"]); self.assertEqual(v["warnings"], ["check it"])
        (out / "result.json").write_text(json.dumps({"return_code": 3, "error_string": "Fail"}))
        self.assertFalse(bambu_studio.validate_slice_output(str(out))["ok"])


class PreflightAndLiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir(self)
        self.art = write_gcode_3mf(self.tmp / "a.gcode.3mf")

    def test_verdict_is_always_preflight_only(self):
        rec = pf.build_preflight(str(self.art), {}, str(self.tmp / "o"))
        self.assertEqual(rec["verdict"], pf.VERDICT)
        self.assertEqual(rec["authorization"], "non-authorizing-preflight-only")
        self.assertIn("print submission unavailable", rec["transport_blockers"])
        self.assertTrue(rec["unresolved_gaps"])
        self.assertIn("printing", rec["must_not_claim"])

    def test_stale_ladder_evidence_is_flagged(self):
        other = run_ladder(str(write_box_stl(self.tmp / "other.stl")), str(self.tmp / "l"), render=False)
        rec = pf.build_preflight(str(self.art), {}, str(self.tmp / "o"), ladder=other)
        self.assertTrue(any("different artifact hash" in g for g in rec["unresolved_gaps"]))

    def test_records_with_secrets_are_refused(self):
        with self.assertRaises(pf.SecretLeak):
            pf.build_preflight(str(self.art), {"orientation": "flat", "access_code": "12345678"}, str(self.tmp / "o"))
        self.assertTrue(pf.scan_for_secrets({"a": {"device_serial": "x"}}))

    def test_print_command_always_refuses(self):
        self.assertEqual(cli(["print"]), 69)

    def test_approval_is_exact_fresh_and_human_supplied(self):
        with self.assertRaises(ApprovalDenied):
            obtain_approval("APPROVE BAMBU READONLY CAPTURE", "approve bambu readonly capture")
        with self.assertRaises(ApprovalDenied):
            obtain_approval("APPROVE BAMBU READONLY CAPTURE", None, interactive=False)
        self.assertEqual(obtain_approval(light_phrase("on"), "APPROVE BAMBU LIGHT ON"), "APPROVE BAMBU LIGHT ON")
        with self.assertRaises(ApprovalDenied):  # a light approval is not print/other authorization
            obtain_approval(light_phrase("off"), "APPROVE BAMBU LIGHT ON")

    def test_protected_operations_are_quarantined(self):
        for op in ("camera", "nozzle-map", "submit", "control"):
            self.assertEqual(cli(["live", op]), 69)
        with self.assertRaises(Quarantined):
            live.quarantined("print submission")

    def test_public_distribution_has_no_live_transport(self):
        self.assertFalse(Path(live.__file__).with_name("vendor").exists())
        for op in ("readonly", "light", "light-fixture-test"):
            self.assertEqual(cli(["live", op]), 69)


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory.load(EXAMPLE)

    def test_shipped_items_have_zero_stock_and_cannot_be_reserved(self):
        self.assertEqual(self.inv.get("DEMO-SPACER").available, 0)
        with self.assertRaises(ValueError):
            self.inv.reserve("DEMO-SPACER", 1)

    def test_receiving_and_measuring_unlocks_fit_anchoring(self):
        inv = self.inv
        item = inv.receive("DEMO-SPACER", 6)
        self.assertEqual(item.available, 6)
        self.assertFalse(item.can_anchor_fit())
        bom = [{"id": item.id, "required_quantity": 2, "fit_critical": True}]
        self.assertFalse(inv.check_bom(bom)["buildable"])
        inv.record_measurement(item.id, {"od_mm": [5.97, 6.01]})
        self.assertTrue(inv.check_bom(bom)["buildable"])
        inv.reserve(item.id, 2)
        self.assertEqual((item.available, item.reserved_quantity), (4, 2))
        inv.consume(item.id, 2)
        self.assertEqual((item.available, item.reserved_quantity, item.consumed_quantity), (4, 0, 2))

    def test_label_alone_cannot_confirm_fit(self):
        pin = self.inv.get("DEMO-PIN")
        self.assertEqual(pin.available, 3)
        self.assertFalse(pin.can_anchor_fit())

    def test_provisional_user_reports_are_not_stock(self):
        self.assertEqual(self.inv.get("DEMO-GAUGE").available, 0)


class LinuxPortabilityTests(unittest.TestCase):
    def test_openscad_container_needs_only_docker_engine(self):
        c = Config.load(); c.workspace_root = str(temp_dir(self)); c.docker_bin = "/x/docker"; c.docker_host = ""
        self.assertEqual(openscad.select_mode(c), "container")
        cmd = openscad.container_command(["-o", "a.stl", "a.scad"], c.workspace_root, c, check_runtime=False)
        self.assertNotIn("--host", cmd)
        c.docker_host = "unix:///run/user/1000/docker.sock"
        cmd = openscad.container_command(["-o", "a.stl", "a.scad"], c.workspace_root, c, check_runtime=False)
        self.assertEqual(cmd[1:3], ["--host", "unix:///run/user/1000/docker.sock"])

    def test_no_macos_dependency(self):
        import re
        root = Path(__file__).resolve().parents[1]
        pattern = re.compile(r"/Applications/|~/Library|Library/Application Support|colima|seatbelt|Darwin|"
                             r"/usr/bin/lipo|/usr/bin/arch|PlistBuddy|sw_vers|\.dylib|libproc|codex-skill-runtimes|"
                             r"is_macos|macos-graphics", re.IGNORECASE)
        offenders = []
        for path in [*root.joinpath("p3d").rglob("*"), root / "config.example.toml", root / "Dockerfile",
                     *root.joinpath("docker").rglob("*")]:
            if not path.is_file() or path.suffix == ".pyc":
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(root)}:{n}: {line.strip()[:100]}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
