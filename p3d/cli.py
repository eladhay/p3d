"""``p3d``: one command line for everything the two skills' scripts did, plus the verification pipeline."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import __version__
from .fsutil import emit_json

# command -> (module, callable, fixed leading args). The callable receives the remaining argv.
PASSTHROUGH = {
    "mesh-report": ("p3d.mesh.report", "main", []),
    "compare-meshes": ("p3d.mesh.compare", "main", []),
    "mating-plane": ("p3d.mesh.mating", "main", []),
    "three-mf-report": ("p3d.threemf.report", "main", []),
    "assembly-report": ("p3d.threemf.assembly", "main", []),
    "config-3mf": ("p3d.threemf.config3mf", "main", []),
    "gcode-report": ("p3d.gcode.evidence", "main", ["inspect"]),
    "layer-render": ("p3d.gcode.evidence", "main", ["render"]),
    "approval-bundle": ("p3d.gcode.evidence", "main", ["bundle"]),
    "live-state": ("p3d.gcode.evidence", "main", ["state"]),
    "legacy-preflight-guard": ("p3d.preflight.legacy_guard", "main", []),
}


def _passthrough(name: str, rest: list[str]) -> int:
    module, func, lead = PASSTHROUGH[name]
    return int(getattr(importlib.import_module(module), func)([*lead, *rest]) or 0)


def _cmd_tool_report(_a) -> int:
    from .tools.report import tool_report
    report = tool_report()
    emit_json(report)
    return 0 if report["required_core_ok"] else 1  # like the skill: missing analysis environment exits 1


def _cmd_setup(a) -> int:
    from .tools.install import setup
    try:
        emit_json(setup(a.tool, a.sha256, url=a.url or "", file=a.file or "", version=a.version or ""))
    except (ValueError, RuntimeError) as exc:
        print(f"p3d setup: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_verify(a) -> int:
    from .verify.ladder import invalidate, run_ladder
    invalidate(a.out)           # before any input is read or sliced: an earlier run's record never outlives this one
    contract = json.loads(Path(a.contract).read_text()) if a.contract else None
    native = info = None
    if a.slice_project:
        from .tools import bambu_studio
        work = Path(a.out) / "native"
        info = bambu_studio.info(a.slice_project, str(work / "datadir")).summary()
        native = bambu_studio.slice_project(a.slice_project, str(work / "slice"), str(work / "datadir"), a.plate)
    result = run_ladder(a.source, a.out, before=a.before, expect_sha256=a.expect_sha256, contract_items=contract,
                        gcode=a.gcode, control_gcode=a.control_gcode, gcode_result=a.result,
                        expect_settings=a.expect_settings, require_same_topology=a.require_same_topology,
                        require_same_members=a.require_same_members,
                        allow_metadata_change=tuple(a.allow_metadata_change or ()), expect_bodies=a.expect_bodies,
                        render=not a.no_render, bed_z=a.bed_z, corroborate=a.corroborate,
                        native_slice=native, native_info=info,
                        log=lambda *m: print(*m, file=sys.stderr, flush=True))   # progress apart from the table
    print(f"{'level':<22}{'status':<16}first finding")
    for lv in result["levels"]:
        print(f"{lv['index']}. {lv['level']:<19}{lv['status']:<16}{(lv['findings'] or [''])[0][:70]}")
    print("\n" + result["evidence_statement"])
    print(f"Full record: {Path(a.out) / 'ladder.json'}")
    return 2 if result["levels_failed"] else 0


def _cmd_views(a) -> int:
    from .mesh.io import load_parts
    from .verify.views import render_all
    emit_json(render_all(load_parts(a.mesh), a.out, size_px=a.size))
    return 0


def _cmd_bed(a) -> int:
    from .mesh.io import load_parts
    from .verify.bedcontact import bed_contact
    emit_json(bed_contact(load_parts(a.mesh), bed_z=a.bed_z, tolerance=a.tol))
    return 0


def _cmd_toolpath(a) -> int:
    from .gcode.toolpath import compare_path_complexity, path_stats
    stats = path_stats(a.gcode)
    out = {"candidate": stats}
    if a.control:
        control = path_stats(a.control)
        out.update(control=control, comparison=compare_path_complexity(stats, control))
    emit_json(out)
    return 0


def _cmd_tolerance(a) -> int:
    from .verify.contract import ToleranceStack
    emit_json(ToleranceStack(measured_mm=a.measured, measurement_uncertainty_mm=a.uncertainty,
                             intended_clearance_mm=a.clearance, process_bias_mm=a.process_bias,
                             process_bias_applied_in=a.process_bias_in, feature=a.feature).resolve())
    return 0


def _cmd_openscad(a) -> int:
    from .tools.base import ToolUnavailable
    from .tools.openscad import openscad
    try:
        r = openscad(a.args, cwd=str(Path.cwd()))
    except ToolUnavailable as exc:
        print(f"p3d: {exc}", file=sys.stderr)
        return exc.exit_code
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


def _cmd_bambu(a) -> int:
    from .tools.base import ToolUnavailable
    from .tools.bambu_studio import studio
    try:
        r = studio(a.args, a.datadir)
    except ToolUnavailable as exc:
        print(f"p3d: {exc}", file=sys.stderr)
        return exc.exit_code
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


def _cmd_slice(a) -> int:
    from .tools.base import ToolUnavailable
    from .tools.bambu_studio import slice_project
    try:
        res = slice_project(a.project, a.out, a.datadir, a.plate)
    except ToolUnavailable as exc:
        print(f"p3d: {exc}", file=sys.stderr)
        return exc.exit_code
    emit_json(res)
    return 0 if res["ok"] else 2


def _cmd_secondary(a) -> int:
    from .tools import secondary
    from .tools.base import ToolUnavailable
    try:
        if a.tool == "prusa":
            r = secondary.prusa(a.args, a.dir)
        elif a.tool == "cadquery":
            r = secondary.cadquery(a.args[0], a.dir, a.args[1:])
        else:
            r = secondary.pymeshlab_report(a.args[0], a.args[1:])
    except ToolUnavailable as exc:
        print(f"p3d: {exc}", file=sys.stderr)
        return exc.exit_code
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


def _cmd_rules(a) -> int:
    from .knowledge import rules
    if a.doc:
        print(rules.read_doc(a.doc))
    elif a.list_docs:
        print("\n".join(rules.list_docs()))
    elif a.ladder:
        for lv in rules.ladder():
            print(f"{lv['level']}. {lv['name']}: {lv['text']}\n")
    else:
        for r in rules.rules_for(a.topic):
            print(f"[{r['id']}] ({', '.join(r['tags'])}) {r['text']}\n")
    return 0


def _cmd_inventory(a) -> int:
    from .inventory.store import Inventory
    inv = Inventory.load(a.file)
    if a.action == "list":
        emit_json([{"id": i.id, "procurement": i.procurement, "verified_available": i.available,
                    "use_evidence": i.use_evidence, "provisional": i.provisional} for i in inv.items.values()])
        return 0
    if a.action == "check-bom":
        result = inv.check_bom(json.loads(Path(a.bom).read_text()))
        emit_json(result)
        return 0 if result["buildable"] else 2
    if not a.file:
        print("p3d: mutating inventory actions need --file <your-copy.json> (the default inventory is empty)", file=sys.stderr)
        return 64
    if a.action == "receive":
        inv.receive(a.id, a.quantity)
    elif a.action == "measure":
        inv.record_measurement(a.id, json.loads(a.data), a.function_checked)
    elif a.action == "reserve":
        inv.reserve(a.id, a.quantity)
    elif a.action == "consume":
        inv.consume(a.id, a.quantity)
    inv.save()
    print(f"{a.id}: verified available {inv.get(a.id).available}")
    return 0


def _cmd_preflight(a) -> int:
    from .preflight.record import build_preflight, handoff_text
    load = lambda p: json.loads(Path(p).read_text()) if p else None  # noqa: E731
    record = build_preflight(
        a.artifact, load(a.job) or {}, a.out, ladder=load(a.ladder), slice_result=load(a.slice_result),
        approval_bundle_manifest=a.approval_manifest, live_summary=a.live_summary,
        physical_confirmations=load(a.confirmations), component_bom=load(a.bom))
    print(handoff_text(record))
    return 0


def _cmd_print(_a) -> int:
    from .preflight.record import refuse_submit
    try:
        refuse_submit()
    except PermissionError as exc:
        print(f"p3d: {exc}", file=sys.stderr)
    return 69


def _cmd_live(a) -> int:
    from .live import live
    from .live.gates import CAPABILITIES, Quarantined
    if a.action == "capabilities":
        emit_json([{"capability": c, "status": s, "note": n} for c, s, n in CAPABILITIES])
        return 0
    try:
        live.quarantined(a.action)
    except Quarantined as exc:
        print(f"p3d: {exc}", file=sys.stderr)
        return exc.exit_code


def _cmd_edit3mf(a) -> int:
    from .threemf.edit import move_vertices
    res = move_vertices(a.src, a.dst, a.member, a.box_min, a.box_max, a.delta)
    emit_json(res)
    return 0 if res["only_target_member_changed"] and res["protected_metadata_unchanged"] else 2


def _cmd_build3mf(a) -> int:
    from .threemf.project_builder import BuildError, build_project
    try:
        emit_json(build_project(a.job, a.out))
    except BuildError as exc:
        emit_json({"built": False, "problems": exc.problems})
        return 2
    return 0


def _cmd_assemble(a) -> int:
    from .assembly.pipeline import assemble_project
    from .assembly.params import GraphParams
    try:
        params = GraphParams.resolve(a.params)
    except (OSError, ValueError) as exc:
        print(f"p3d assemble: --params: {exc}", file=sys.stderr)
        return 2
    r = assemble_project(a.project, a.out, preview=not a.no_preview, effort=a.effort,
                         diagnostic_preview=a.diagnostic_preview, graph_out=a.graph_out, params=params)
    if "tree" in r:
        print(f"accepted={r['accepted']} status={r['status']} attached={len(r['tree'])} unattached={r['unattached']}"
              + (f" (placement: {r['placement']['status']})" if r.get("placement") else "")
              + (f" graph={r['graph_files']}" if r.get("graph_files") else ""))
    elif "groups" in r:
        print(f"accepted={r['accepted']} status={r['status']} groups={len(r['groups'])} "
              f"components={r['validation']['components']} ambiguous={r['ambiguous_groups']} failures={r['failures']}"
              + (f" (assembly graph: {r['graph_stage']['status']})" if r.get("graph_stage") else ""))
    elif "graph" in r:
        print(f"accepted={r['accepted']} status={r.get('status')} components={r['graph']['after']['components']} "
              "outliers=" + ", ".join(f"{k}:{v.get('status')}" for k, v in r["outliers"].items())
              + (f" failures={r['failures']}" if r.get("failures") else ""))
    else:
        print(f"accepted={r['accepted']} status={r.get('status')} reason={r.get('reason')}")
    return 0 if r["accepted"] else 2


def _cmd_params(a) -> int:
    from .assembly.params import GraphParams
    try:
        params = GraphParams.from_json(a.file) if a.file else GraphParams()
    except (OSError, ValueError) as exc:
        print(f"p3d params: {exc}", file=sys.stderr)
        return 2
    if a.changed:
        emit_json({"hash": params.digest(), "changed": params.changed()})
    else:
        print(params.to_json(), end="")
    return 0


def _cmd_layers(a) -> int:
    from .assembly.pipeline import analyse_project_layers
    analyse_project_layers(a.project, a.out, plates=a.plate, pixel=a.pixel)
    return 0


def _cmd_agent(a) -> int:
    from .agent.engine import run_agent
    run_agent(a.task, a.workspace)
    return 0


def _cmd_init(a) -> int:
    root = Path(a.dir)
    for sub in ("work", "outputs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    print(f"workspace ready: {root}/work (temporary) and {root}/outputs (final deliverables)")
    return 0


# Commands that forward their arguments to an external tool: only the engine's own option is taken out;
# everything else (including options such as `-o` or `--info`) is passed through in its original order.
FORWARDING = {"openscad": (None, None), "bambu": ("--datadir", None),
              "prusa": ("--dir", "work/secondary"), "cadquery": ("--dir", "work/secondary"),
              "pymeshlab": ("--dir", "work/secondary")}


def _forwarding_args(argv: list[str]) -> argparse.Namespace:
    command, rest = argv[0], list(argv[1:])
    if rest in (["-h"], ["--help"]):
        build_parser().parse_args([command, "--help"])
    option, default = FORWARDING[command]
    value = default
    if option:
        for i, token in enumerate(rest):
            if token == option and i + 1 < len(rest):
                value = rest[i + 1]
                del rest[i:i + 2]
                break
            if token.startswith(option + "="):
                value = token.split("=", 1)[1]
                del rest[i]
                break
        if value is None:
            build_parser().error(f"{command}: {option} is required")
    if rest[:1] == ["--"]:
        rest = rest[1:]
    ns = argparse.Namespace(command=command, args=rest)
    if command == "openscad":
        ns.func = _cmd_openscad
    elif command == "bambu":
        ns.func, ns.datadir = _cmd_bambu, value
    else:
        ns.func, ns.dir, ns.tool = _cmd_secondary, value, command
    return ns


def build_parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="p3d", description=__doc__)
    top.add_argument("--version", action="version", version=f"p3d {__version__}")
    sub = top.add_subparsers(dest="command", required=True, metavar="<command>")

    for name in PASSTHROUGH:
        sub.add_parser(name, add_help=False, help=f"see `p3d {name} --help`")
    sub.add_parser("tool-report", help="live tool and runtime status").set_defaults(func=_cmd_tool_report)
    su = sub.add_parser("setup", help="install a pinned, checksum-verified official AppImage (no Docker needed)")
    su.add_argument("tool", choices=["bambu-studio", "openscad"])
    su.add_argument("--sha256", required=True, help="SHA-256 you computed from the official release file")
    su.add_argument("--url", help="official https release asset URL"); su.add_argument("--file", help="already-downloaded AppImage")
    su.add_argument("--version", help="version label recorded with the install, e.g. 02.08.02.61")
    su.set_defaults(func=_cmd_setup)

    v = sub.add_parser("verify", help="run the seven-level verification ladder")
    v.add_argument("source"); v.add_argument("--out", required=True)
    v.add_argument("--before"); v.add_argument("--expect-sha256"); v.add_argument("--contract")
    v.add_argument("--gcode"); v.add_argument("--control-gcode"); v.add_argument("--result")
    v.add_argument("--expect-settings"); v.add_argument("--slice-project"); v.add_argument("--plate", type=int, default=0)
    v.add_argument("--require-same-topology", action="store_true")
    v.add_argument("--require-unchanged-metadata", action="store_true", help="default; kept for compatibility")
    v.add_argument("--allow-metadata-change", action="append", metavar="MEMBER",
                   help="a protected Metadata/ member that is intended to change (repeatable)")
    v.add_argument("--require-same-members", action="store_true")
    v.add_argument("--expect-bodies", type=int, help="expected number of disconnected bodies in total")
    v.add_argument("--no-render", action="store_true"); v.add_argument("--corroborate", action="store_true")
    v.add_argument("--bed-z", type=float, default=0.0)
    v.set_defaults(func=_cmd_verify)

    w = sub.add_parser("views", help="render front/rear/left/right/top/bottom/isometric PNGs")
    w.add_argument("mesh"); w.add_argument("--out", required=True); w.add_argument("--size", type=int, default=700)
    w.set_defaults(func=_cmd_views)

    b = sub.add_parser("bed-contact", help="real horizontal bed-contact area per volume")
    b.add_argument("mesh"); b.add_argument("--bed-z", type=float, default=0.0); b.add_argument("--tol", type=float, default=0.05)
    b.set_defaults(func=_cmd_bed)

    t = sub.add_parser("toolpath", help="G-code per-feature segment statistics (+ complexity vs control)")
    t.add_argument("gcode"); t.add_argument("--control"); t.set_defaults(func=_cmd_toolpath)

    tol = sub.add_parser("tolerance", help="resolve a fit dimension from a tolerance stack")
    tol.add_argument("--measured", type=float, required=True); tol.add_argument("--uncertainty", type=float, default=0.0)
    tol.add_argument("--clearance", type=float, default=0.0); tol.add_argument("--process-bias", type=float, default=0.0)
    tol.add_argument("--process-bias-in", choices=["cad", "slicer", "none"], default="none")
    tol.add_argument("--feature", choices=["hole", "pin"], default="hole")
    tol.set_defaults(func=_cmd_tolerance)

    o = sub.add_parser("openscad", help="pinned OpenSCAD runner (arguments pass through)")
    o.add_argument("args", nargs=argparse.REMAINDER); o.set_defaults(func=_cmd_openscad)
    bm = sub.add_parser("bambu", help="Bambu Studio CLI with an isolated data dir (never opens the GUI)")
    bm.add_argument("--datadir", required=True); bm.add_argument("args", nargs=argparse.REMAINDER); bm.set_defaults(func=_cmd_bambu)
    sl = sub.add_parser("slice", help="isolated native slice + result.json acceptance check")
    sl.add_argument("project"); sl.add_argument("--out", required=True); sl.add_argument("--datadir", required=True)
    sl.add_argument("--plate", type=int, default=0); sl.set_defaults(func=_cmd_slice)
    for tool in ("prusa", "cadquery", "pymeshlab"):
        sp = sub.add_parser(tool, help=f"secondary tool: {tool} (corroboration only)")
        sp.add_argument("--dir", default="work/secondary"); sp.add_argument("args", nargs=argparse.REMAINDER)
        sp.set_defaults(func=_cmd_secondary, tool=tool)

    r = sub.add_parser("rules", help="learned defaults, verification ladder and reference documents")
    r.add_argument("--topic", action="append"); r.add_argument("--doc"); r.add_argument("--list-docs", action="store_true")
    r.add_argument("--ladder", action="store_true"); r.set_defaults(func=_cmd_rules)

    inv = sub.add_parser("inventory", help="component inventory (procurement / stock / use evidence)")
    inv.add_argument("action", choices=["list", "check-bom", "receive", "measure", "reserve", "consume"])
    inv.add_argument("--file", help="local inventory JSON (default is empty)"); inv.add_argument("--bom"); inv.add_argument("--id"); inv.add_argument("--quantity", type=int, default=0)
    inv.add_argument("--data", default="{}"); inv.add_argument("--function-checked", action="store_true")
    inv.set_defaults(func=_cmd_inventory)

    pf = sub.add_parser("preflight", help="build a NON-AUTHORIZING preflight record for one exact artifact")
    pf.add_argument("artifact"); pf.add_argument("--out", required=True); pf.add_argument("--job"); pf.add_argument("--ladder")
    pf.add_argument("--slice-result"); pf.add_argument("--approval-manifest"); pf.add_argument("--live-summary")
    pf.add_argument("--confirmations"); pf.add_argument("--bom"); pf.set_defaults(func=_cmd_preflight)
    sub.add_parser("print", help="always refuses: submission is unavailable").set_defaults(func=_cmd_print)

    lv = sub.add_parser("live", help="offline capability report (all live printer calls refused)")
    lv.add_argument("action", choices=["capabilities", "readonly", "light", "light-fixture-test", "camera", "nozzle-map", "submit", "control"])
    lv.add_argument("arg", nargs="?"); lv.add_argument("--country", help=argparse.SUPPRESS)
    lv.add_argument("--approval", help=argparse.SUPPRESS)
    lv.add_argument("--monitor-seconds", type=int, help=argparse.SUPPRESS)
    lv.add_argument("--monitor-until-layer", type=int, help=argparse.SUPPRESS)
    lv.set_defaults(func=_cmd_live)

    ed = sub.add_parser("edit-3mf", help="mesh-only edit: move vertices in a region; all other members stay byte-identical")
    ed.add_argument("src"); ed.add_argument("dst"); ed.add_argument("--member", required=True, help="e.g. 3D/Objects/object_1.model")
    ed.add_argument("--box-min", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    ed.add_argument("--box-max", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    ed.add_argument("--delta", type=float, nargs=3, required=True, metavar=("DX", "DY", "DZ"))
    ed.set_defaults(func=_cmd_edit3mf)

    bj = sub.add_parser("build-3mf", help="build an offline Bambu project 3MF in-engine from a job file "
                        "(meshes, orientation, plates, filaments, settings)")
    bj.add_argument("job", help="job JSON (see docs/BUILD_3MF.md)"); bj.add_argument("--out", required=True)
    bj.set_defaults(func=_cmd_build3mf)

    asm_p = sub.add_parser("assemble", help="solve a plate-layout Bambu project into its assembled pose (+ preview 3MF)")
    asm_p.add_argument("project"); asm_p.add_argument("--out", required=True)
    previews = asm_p.add_mutually_exclusive_group()
    previews.add_argument("--no-preview", action="store_true")
    previews.add_argument("--diagnostic-preview", action="store_true",
                          help="also export rejected engine poses for inspection; never changes acceptance")
    asm_p.add_argument("--effort", choices=["fast", "normal", "thorough"], default="normal",
                       help="placement search budget per group (cost is estimated up front and logged; no timeouts)")
    asm_p.add_argument("--graph-out", default=None, metavar="DIR",
                       help="write the assembly graph there (graph.json + graph.html) for troubleshooting; "
                       "graph.json says why when the graph stage did not run")
    asm_p.add_argument("--params", default=None, metavar="FILE",
                       help="the engine's tuned thresholds from a JSON file (unknown keys are an error, missing ones "
                       "take the defaults; default: $P3D_GRAPH_PARAMS, else the built-in values); see `p3d params`")
    asm_p.set_defaults(func=_cmd_assemble)
    prm = sub.add_parser("params", help="print the assembly engine's tuned thresholds as JSON (the defaults, or FILE's "
                         "merged onto them) for `p3d assemble --params`")
    prm.add_argument("file", nargs="?", default=None, help="a params JSON file to check and print in full")
    prm.add_argument("--changed", action="store_true", help="print only the params that differ from the defaults")
    prm.set_defaults(func=_cmd_params)
    lay = sub.add_parser("layers", help="native geometric layer analysis per printed part (no slicer needed)")
    lay.add_argument("project"); lay.add_argument("--out"); lay.add_argument("--plate", type=int, action="append")
    lay.add_argument("--pixel", type=float, default=0.2); lay.set_defaults(func=_cmd_layers)

    ag = sub.add_parser("agent", help="optional remote assistant (sends task and tool outputs)",
                        description="The external model receives your task and workspace-derived tool outputs. "
                                    "Review p3d rules --doc agent-privacy.md first.")
    ag.add_argument("task"); ag.add_argument("--workspace", default="."); ag.set_defaults(func=_cmd_agent)
    ini = sub.add_parser("init", help="create work/ and outputs/ directories")
    ini.add_argument("dir", nargs="?", default="."); ini.set_defaults(func=_cmd_init)
    return top


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        # progress lines reach a redirected log as they happen, not only when a buffer fills (a run killed for
        # memory or time would otherwise lose its last stages)
        sys.stdout.reconfigure(line_buffering=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "live-state" and not any(x.startswith("--hms-catalog-dir") for x in argv):
        from .config import Config
        catalog = Config.load().hms_catalog_dir
        if catalog:
            argv += ["--hms-catalog-dir", catalog]
    if argv and argv[0] in PASSTHROUGH:
        try:
            return _passthrough(argv[0], argv[1:])
        except (OSError, ValueError, KeyError) as exc:
            print(f"p3d {argv[0]}: {exc}", file=sys.stderr)
            return 2
    if argv and argv[0] in FORWARDING:
        args = _forwarding_args(argv)
    else:
        args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (OSError, ValueError, KeyError, PermissionError) as exc:
        print(f"p3d {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
