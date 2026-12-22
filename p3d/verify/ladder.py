"""The skill's seven-level verification ladder as a deterministic, honest pipeline.

Each level returns a status:
  passed          every check that level defines was run and passed
  failed          at least one check failed
  partial         some checks passed, others could not be automated (listed)
  needs_judgment  evidence was produced but a human/agent must inspect it; never auto-passed
  not_run         prerequisite or input absent (reason given)

``ladder.json`` is rewritten atomically as each level completes, with ``status: incomplete`` and the level in
progress (``stage``) until the last one: a later level that fails or a run killed for memory keeps the completed
levels, and the levels not reached count as not run.

The engine never upgrades a static or visual check into collision validation. ``evidence_statement``
lists exactly which labelled checks ran, using the skill's evidence language.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from ..fsutil import emit_json, source_record
from ..telemetry import peak_mb, stamp as _stamp
from ..gcode import evidence as gev
from ..gcode import toolpath
from ..mesh import io as mio
from ..mesh.compare import compare_meshes
from ..mesh.report import build_report
from ..threemf.report import compare as compare_3mf, inspect as inspect_3mf
from . import bedcontact, contract as ct, views

LEVELS = ["freshness", "dimensions", "topology", "change_scope", "fit_and_visuals", "layer_behavior",
          "native_application"]
DEFECT_KEYS = ("boundary_edge_count", "nonmanifold_edge_count", "broken_face_count",
               "degenerate_face_count", "duplicate_face_count")


def _level(name: str, status: str, **kw) -> dict:
    return {"level": name, "index": LEVELS.index(name) + 1, "status": status, **kw}


def run_ladder(
    source: str,
    out_dir: str,
    *,
    before: Optional[str] = None,
    expect_sha256: Optional[str] = None,
    contract_items: Optional[list] = None,
    gcode: Optional[str] = None,
    control_gcode: Optional[str] = None,
    gcode_result: Optional[str] = None,
    expect_settings: Optional[str] = None,
    require_same_topology: bool = False,
    require_unchanged_metadata: bool = True,
    require_same_members: bool = False,
    allow_metadata_change: tuple = (),
    expect_bodies: Optional[int] = None,
    render: bool = True,
    bed_z: float = 0.0,
    corroborate: bool = False,
    native_slice: Optional[dict] = None,
    native_info: Optional[dict] = None,
    log=None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    levels: list[dict] = []
    labels: list[str] = []
    progress: list[dict] = []
    record = None
    src = Path(source)
    stamp = _stamp(log or (lambda *a: None), started)

    def persist(**extra) -> dict:
        result = _result(levels, labels, record, started, progress, **extra)
        emit_json(result, out / "ladder.json")
        return result

    def done(lv: dict) -> None:
        """A completed level: recorded and persisted before the next one starts."""
        levels.append(lv)
        progress.append({"level": lv["level"], "seconds": round(time.time() - started, 3), "peak_mb": peak_mb()})
        stamp(f"ladder: {lv['index']}. {lv['level']}: {lv['status']}")
        if lv["index"] < len(LEVELS):
            persist(stage=LEVELS[lv["index"]])

    try:
        # 1. freshness ---------------------------------------------------------------------------
        persist(stage=LEVELS[0])                    # before hashing: an earlier run's record never outlives this one
        record = source_record(src)
        if expect_sha256 and record["sha256"] != expect_sha256:
            done(_level("freshness", "failed", record=record,
                            findings=[f"SHA-256 {record['sha256'][:12]} differs from expected {expect_sha256[:12]}"]))
        else:
            done(_level("freshness", "passed", record=record,
                            findings=["source path, mtime, size and SHA-256 are bound to the file actually inspected"]
                            + ([] if expect_sha256 else ["no expected hash supplied: freshness is recorded, not compared"])))

        # 2 + 3. dimensions and topology ----------------------------------------------------------
        parts = mio.load_parts(src)
        report = build_report(src)
        combined = report["combined"]
        labels.append("mesh/topology check")
        dim_findings = [f"extents X/Y/Z = {[round(x, 4) for x in combined['extents']]} mm",
                        f"volume = {combined['volume']:.4f} mm^3, parts = {report['part_count']}"]
        if contract_items:
            problems = ct.validate_contract(contract_items)
            checked = ct.check_contract(contract_items, combined) if not problems else None
            if problems:
                done(_level("dimensions", "failed", report=combined, findings=dim_findings + problems))
            else:
                status = "failed" if not checked["all_checked_passed"] else ("partial" if checked["unverified"] else "passed")
                done(_level("dimensions", status, report=combined, contract=checked,
                                findings=dim_findings + [f"{len(checked['unverified'])} contract item(s) need a "
                                                         "cross-section or physical measurement"]))
        else:
            done(_level("dimensions", "partial", report=combined,
                            findings=dim_findings + ["no measurement contract supplied: only overall bounds were measured; "
                                                     "inner dimensions, walls and clearances are unverified"]))

        # Skill level 3: watertightness, winding, positive volume, degenerate faces, duplicate faces, disconnected bodies.
        topo_ok, topo_findings = True, []
        for p in report["parts"]:
            bad = []
            if not (p["is_watertight"] and p["is_volume"]):
                bad.append(f"watertight={p['is_watertight']} volume={p['is_volume']} "
                           f"boundary_edges={p['boundary_edge_count']} non_manifold={p['nonmanifold_edge_count']}")
            if not p["is_winding_consistent"]:
                bad.append("inconsistent winding")
            if p["degenerate_face_count"] or p["duplicate_face_count"]:
                bad.append(f"degenerate_faces={p['degenerate_face_count']} duplicate_faces={p['duplicate_face_count']}")
            if bad:
                topo_ok = False
                topo_findings.append(f"{p['name']}: " + "; ".join(bad))
        bodies = sum(p["body_count"] for p in report["parts"])
        bodies_status = "ok"
        if expect_bodies is not None and bodies != expect_bodies:
            topo_ok = False
            topo_findings.append(f"{bodies} disconnected bodies found, {expect_bodies} expected")
        elif expect_bodies is None and any(p["body_count"] > 1 for p in report["parts"]):
            bodies_status = "unconfirmed"
            topo_findings.append("disconnected bodies inside a part: " + ", ".join(
                f"{p['name']}={p['body_count']}" for p in report["parts"] if p["body_count"] > 1)
                + " (confirm they are intended, or pass --expect-bodies)")
        provenance = None
        if before:
            base = build_report(before)["combined"]
            provenance = {}
            for key in DEFECT_KEYS:
                a, b = combined[key], base[key]
                provenance[key] = {"before": b, "after": a,
                                   "classification": ("none" if a == 0 else "source-inherited" if a <= b else "edit-created")}
        corroboration = None
        if corroborate:
            from ..tools import secondary
            from ..tools.base import ToolUnavailable
            try:
                res = secondary.pymeshlab_report(str(src))
                corroboration = {"tool": "pymeshlab", "returncode": res.returncode, "stdout": res.stdout[-3000:]}
                labels.append("independent MeshLab topology opinion")
            except ToolUnavailable as exc:
                corroboration = {"tool": "pymeshlab", "unavailable": str(exc)}
        topo_status = "failed" if not topo_ok else ("partial" if bodies_status == "unconfirmed" else "passed")
        done(_level("topology", topo_status, parts=report["parts"], body_count=bodies,
                        defect_provenance=provenance, corroboration=corroboration,
                        findings=topo_findings or ["all parts watertight, winding-consistent, positive volume, no "
                                                   "degenerate or duplicate faces, body count as expected"],
                        note="repair is never automatic: diagnose first, preserve a copy, re-run the full comparison"))

        # 4. change scope -------------------------------------------------------------------------
        if before:
            mc = compare_meshes(before, src)
            findings = [f"same topology: {mc['same_connectivity']}; volume delta {mc['volume_delta']:.4f} mm^3"]
            status = "passed"
            if require_same_topology and not (mc["same_vertex_shape"] and mc["same_connectivity"]):
                status, findings = "failed", findings + ["topology differs but --require-same-topology was set"]
            archive = None
            if src.suffix.lower() == ".3mf" and Path(before).suffix.lower() == ".3mf":
                before_i, after_i = inspect_3mf(before), inspect_3mf(src)
                archive = compare_3mf(before_i, after_i, list(allow_metadata_change))
                archive["zip_integrity"] = {"before": before_i["zip_integrity"], "after": after_i["zip_integrity"]}
                if after_i["zip_integrity"] != "ok":
                    status = "failed"
                    findings.append(f"archive integrity {after_i['zip_integrity']}")
                protected = archive["metadata_changed_unallowed"] + archive["metadata_added"] + archive["metadata_removed"]
                if protected and require_unchanged_metadata:
                    status = "failed"
                    findings.append("protected Metadata members differ (pass --allow-metadata-change <member> for an "
                                    "intended change): " + ", ".join(protected))
                if require_same_members and not archive["same_member_set"]:
                    status = "failed"
                    findings.append(f"archive members differ: added {archive['added']} removed {archive['removed']}")
                findings.append(f"archive: {len(archive['changed'])} changed, {archive['unchanged_count']} byte-identical")
                labels.append("settings preserved" if not protected else "metadata changed")
            done(_level("change_scope", status, mesh=mc, archive=archive, findings=findings))
        else:
            done(_level("change_scope", "not_run", findings=["no --before baseline supplied"]))

        # 5. fit and visuals ----------------------------------------------------------------------
        if render:
            vr = views.render_all(parts, str(out / "views"))
            labels.append("visual fit check")
            done(_level("fit_and_visuals", "needs_judgment", views=vr,
                            findings=["seven views rendered; inspect them and run `p3d mating-plane` on planar joints. "
                                      "Numerical proximity/cross-section evidence is still required for fit claims."]))
        else:
            done(_level("fit_and_visuals", "not_run", findings=["rendering disabled"]))

        # 6. layer behavior -----------------------------------------------------------------------
        contact = bedcontact.bed_contact(parts, bed_z=bed_z)
        l6_findings, l6_status = [], "partial"
        floating = [c["name"] for c in contact if c.get("contact_area_mm2", 0) <= 0]
        for c in contact:
            l6_findings.append(f"{c['name']}: bed contact {c['contact_area_mm2']:.2f} mm^2"
                               + (f" ({c['note']})" if c.get("note") else ""))
        stats = control_stats = comparison = None
        if gcode:
            stats = toolpath.path_stats(gcode)
            has_support = stats["support_layer_count"] > 0
            if floating and not has_support:
                l6_status = "failed"
                l6_findings.append("volume(s) with no bed contact and no generated support: " + ", ".join(floating))
            else:
                l6_status = "needs_judgment"
                l6_findings.append("support load paths, first-supported layers, thin-feature continuity and top/bottom "
                                   "closure need review of the rendered layers (bambu-layer-render)")
            if control_gcode:
                control_stats = toolpath.path_stats(control_gcode)
                comparison = toolpath.compare_path_complexity(stats, control_stats)
                if comparison["any_flagged"]:
                    l6_findings.append("path complexity rose sharply versus the control: orientation/process warning")
            labels.append("toolpath statistics")
        else:
            l6_findings.append("no G-code supplied: only geometric bed contact was measured; a warning-free slice "
                               "would still not prove support stability")
        layer_analysis = None
        if src.suffix.lower() == ".3mf" and not str(src).endswith(".gcode.3mf"):
            try:
                from ..assembly.pipeline import analyse_project_layers
                layer_analysis = analyse_project_layers(str(src), str(out / "layers.json"), log=lambda *a: None)
            except (KeyError, ValueError, OSError, TypeError, AttributeError) as exc:  # not a Bambu project
                layer_analysis = {"unavailable": str(exc)}
        if layer_analysis and "volumes" in layer_analysis:
            labels.append("geometric layer analysis")
            for v in layer_analysis["volumes"]:
                if not v["verdict"].startswith("self-supporting"):
                    l6_findings.append(f"plate {v['plate']} {v['name']}: {v['verdict']}")
            mid_air = [v["name"] for v in layer_analysis["volumes"] if v["verdict"].startswith("NO BED CONTACT")]
            islands = [v["name"] for v in layer_analysis["volumes"] if v["floating_island_count"]]
            # per row, not per name (names repeat across objects); a mid-air volume with support enabled is not
            # "support disabled": the slice decides it
            unsupported = sorted({v["name"] for v in layer_analysis["volumes"]
                                  if (v["verdict"].startswith("NO BED CONTACT") or v["floating_island_count"]
                                      or v["overhang_area_mm2_beyond_threshold"] > 0)
                                  and str(v.get("support_enabled")) not in ("1", "true", "True")})
            if gcode is None and unsupported:
                l6_status = "failed"
                l6_findings.append("support required but not enabled for: " + ", ".join(unsupported))
            elif (islands or mid_air) and l6_status == "partial":
                l6_findings.append("mid-air island starts found: inspect generated supports in the sliced layers")
        done(_level("layer_behavior", l6_status, bed_contact=contact, toolpath=stats,
                        control_toolpath=control_stats, complexity_vs_control=comparison,
                        layer_analysis=None if not layer_analysis else
                        {k: layer_analysis[k] for k in ("evidence_label", "volumes", "unavailable") if k in layer_analysis},
                        findings=l6_findings))

        # 7. native application -------------------------------------------------------------------
        # Skill: --info; isolated --slice 0 with result.json; the exact final .gcode.3mf with CONFIG_BLOCK asserted;
        # rendered critical layers and warnings reviewed. Automated checks can fail or support the level; the
        # rendered-layer review always leaves it at needs_judgment, never auto-passed.
        native: dict = {}
        n_findings: list[str] = []
        n_status = "not_run"
        if native_info is not None:
            native["info"] = native_info
            ok = native_info.get("returncode") == 0
            n_findings.append(f"Bambu --info exit {native_info.get('returncode')}")
            n_status = "failed" if not ok else n_status
        package, result_json = None, gcode_result
        if native_slice is not None:
            native["native_slice"] = native_slice
            n_findings.append(f"native slice ok={native_slice['ok']} warnings={native_slice.get('warnings')}")
            if not native_slice["ok"]:
                n_status = "failed"
            else:
                labels.append("native slicer validation")
                packages = [g for g in native_slice.get("gcode_files", []) if g.endswith(".gcode.3mf")]
                package = packages[0] if len(packages) == 1 else None
                result_json = result_json or native_slice.get("result_path")
                if package is None:
                    n_status = "failed"
                    n_findings.append(f"expected exactly one .gcode.3mf from the native slice, found {len(packages)}")
        if package is None:
            package = gcode if gcode and str(gcode).endswith((".gcode.3mf", ".gcode")) else (
                str(src) if str(src).endswith(".gcode.3mf") else None)
        if package:
            insp = gev.inspect_package(Path(package), result_json, expect_settings)
            native["package_inspection"] = insp
            labels.append("exact G-code package verification")
            n_findings.append(f"package {Path(package).name} sha256 {insp['source_sha256'][:12]}: integrity and "
                              f"settings assertions valid={insp['valid']}")
            if not insp["valid"]:
                n_status = "failed"
            if "settings_assertions" not in insp:
                n_findings.append("no --expect-settings supplied: effective outcome-controlling settings not asserted")
            if "slice_result" not in insp:
                n_findings.append("no native result.json supplied: return_code/time/mass not verified")
            elif insp["slice_result"].get("problems"):
                n_status = "failed"
                n_findings.append("result.json " + ", ".join(insp["slice_result"]["problems"]))
            try:
                layers = gev.render_layers(Path(package), out / "critical-layers")
                native["critical_layers"] = {"manifest": str(out / "critical-layers" / "manifest.json"),
                                             "layers": sorted(int(k) for k in layers["layers"])}
                labels.append("critical-layer toolpath renders")
            except (OSError, ValueError, KeyError) as exc:
                n_findings.append(f"critical-layer rendering failed: {exc}")
            if n_status != "failed":
                complete = ("settings_assertions" in insp and "slice_result" in insp and native_info is not None)
                n_status = "needs_judgment" if complete else "partial"
                warnings = (native_slice or {}).get("warnings") or []
                n_findings.append("inspect the rendered critical layers, active filaments, purge/colour-change "
                                  "implications and main-versus-auxiliary time and mass"
                                  + (f"; review slice warnings: {warnings}" if warnings else ""))
                if native_info is None:
                    n_findings.append("Bambu --info was not run (use --slice-project, which runs it)")
        elif n_status != "failed":
            n_findings.append("no sliced package or native slice supplied; run `p3d slice` (Bambu Studio)")
        done(_level("native_application", n_status, **native, findings=n_findings))

    except BaseException as exc:
        # the completed levels stay on record; the level that raised and those after it are not reached
        persist(stage=LEVELS[min(len(levels), len(LEVELS) - 1)], error=f"{type(exc).__name__}: {exc}")
        raise
    return persist()


def invalidate(out_dir: str) -> dict:
    """Replace any earlier record in ``out_dir`` with an ``incomplete`` checkpoint that has no levels, for work a
    caller does before ``run_ladder`` (the native slice it is handed): an earlier run's complete ``ladder.json``
    never outlives a run that fails or is killed there."""
    result = _result([], [], None, time.time(), [], stage=LEVELS[0])
    emit_json(result, Path(out_dir) / "ladder.json")
    return result


def _result(levels: list, labels: list, record: Optional[dict], started: float, progress: list,
            stage: Optional[str] = None, error: Optional[str] = None) -> dict:
    """The ladder record; with ``stage`` (the level in progress) an ``incomplete`` checkpoint whose unreached
    levels count as not run, so no reader can take it for a finished, passing ladder."""
    passed = [lv["level"] for lv in levels if lv["status"] == "passed"]
    unreached = LEVELS[len(levels):] if stage else []
    result = {
        "schema_version": 1,
        "status": "incomplete" if stage else "complete",
        "source": record,
        "levels": levels,
        "levels_passed": passed,
        "levels_failed": [lv["level"] for lv in levels if lv["status"] == "failed"],
        "levels_need_judgment": [lv["level"] for lv in levels if lv["status"] == "needs_judgment"],
        "levels_partial_or_not_run": [lv["level"] for lv in levels if lv["status"] in ("partial", "not_run")]
        + unreached,
        "evidence_statement": _statement(labels, passed),
        "elapsed_seconds": round(time.time() - started, 3),
        "progress": progress,
        "warning": "Do not report a static or visual check as collision validation.",
    }
    if stage:
        result.update(stage=stage, levels_not_reached=unreached)
    if error:
        result["error"] = error
    return result


def _statement(labels: list[str], passed: list[str]) -> str:
    unique = list(dict.fromkeys(labels))
    return ("Evidence produced: " + (", ".join(unique) if unique else "none")
            + ". Levels fully passed: " + (", ".join(passed) if passed else "none") + ".")
