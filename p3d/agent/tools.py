"""Offline model tools. Printer access and personal component records are unavailable.

Writes stay under the task workspace's ``work/`` and ``outputs/`` directories.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ..config import Config
from ..fsutil import source_record
from ..inventory.store import Inventory
from ..knowledge import rules as krules
from ..mesh import io as mio
from ..mesh.compare import compare_meshes
from ..mesh.report import build_report
from ..threemf import assembly as asm
from ..threemf.report import compare as cmp3mf, inspect as insp3mf
from ..verify import bedcontact, contract as ct
from ..verify.ladder import invalidate, run_ladder


class Workspace:
    """Confines every path the model may touch to one task directory."""

    def __init__(self, root: str):
        self.root = Path(root).resolve()
        (self.root / "work").mkdir(parents=True, exist_ok=True)
        (self.root / "outputs").mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str, must_exist: bool = True) -> Path:
        p = Path(path)
        p = (self.root / p) if not p.is_absolute() else p
        p = p.resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError(f"path escapes the task workspace: {path}")
        if must_exist and not p.exists():
            raise FileNotFoundError(str(p))
        return p

    def writable(self, path: str) -> Path:
        p = self.resolve(path, must_exist=False)
        rel = p.relative_to(self.root)
        if not rel.parts or rel.parts[0] not in ("work", "outputs"):
            raise PermissionError("write only under work/ (temporary) or outputs/ (final deliverables)")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def build_tools(ws: Workspace, cfg: Config) -> tuple[list[dict], dict[str, Callable[..., Any]]]:
    # External tools must see this task's workspace even when the configured root is broader.
    cfg = replace(cfg, workspace_root=str(ws.root))
    inv = Inventory()

    def _mesh_report(path: str):
        return build_report(ws.resolve(path))

    def _compare(before: str, after: str):
        return compare_meshes(ws.resolve(before), ws.resolve(after))

    def _3mf_report(path: str, compare_with: str | None = None):
        a = insp3mf(str(ws.resolve(path)))
        out = {"source": a}
        if compare_with:
            b = insp3mf(str(ws.resolve(compare_with)))
            out["other"], out["comparison"] = b, cmp3mf(a, b, [])
        return out

    def _assembly(path: str):
        return asm.analyze(ws.resolve(path), 1e-4)

    def _bed(path: str, bed_z: float = 0.0):
        return bedcontact.bed_contact(mio.load_parts(ws.resolve(path)), bed_z=bed_z)

    opt = lambda x: str(ws.resolve(x)) if x else None  # noqa: E731

    def _ladder(source: str, before: str | None = None, contract: list | None = None, gcode: str | None = None,
                render: bool = True, expect_sha256: str | None = None, result: str | None = None,
                expect_settings: str | None = None, control_gcode: str | None = None,
                allow_metadata_change: list | None = None, expect_bodies: int | None = None,
                native_slice: bool = False, plate: int = 0):
        out = ws.writable(f"work/ladder-{Path(source).stem}/x").parent
        native = info = None
        invalidate(str(out))                        # an earlier complete record never outlives a failed rerun
        if native_slice:
            from ..tools import bambu_studio
            info = bambu_studio.info(str(ws.resolve(source)), str(out / "native" / "datadir"), cfg).summary()
            native = bambu_studio.slice_project(str(ws.resolve(source)), str(out / "native" / "slice"),
                                                str(out / "native" / "datadir"), plate, cfg)
        return run_ladder(str(ws.resolve(source)), str(out), before=opt(before), contract_items=contract,
                          gcode=opt(gcode), render=render, expect_sha256=expect_sha256, gcode_result=opt(result),
                          expect_settings=opt(expect_settings), control_gcode=opt(control_gcode),
                          allow_metadata_change=tuple(allow_metadata_change or ()), expect_bodies=expect_bodies,
                          native_slice=native, native_info=info)

    def _run_main(main, argv: list[str]):
        """Run an engine command and return its JSON output (or text)."""
        import contextlib
        import io
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = main(argv) or 0
        text = buf.getvalue()
        try:
            payload = json.loads(text) if text.strip() else None
        except ValueError:
            payload = text[-4000:]
        return {"exit_code": int(code), "result": payload, "stderr": err.getvalue()[-2000:]}

    def _mating(parent: str, child: str, axis: list, max_separation: float | None = None,
                max_overlap: float | None = None, target_overlap: float | None = None):
        from ..mesh import mating
        argv = [str(ws.resolve(parent)), str(ws.resolve(child)), "--axis", *map(str, axis)]
        for flag, v in (("--max-separation", max_separation), ("--max-overlap", max_overlap),
                        ("--target-overlap", target_overlap)):
            if v is not None:
                argv += [flag, str(v)]
        return _run_main(mating.main, argv)

    def _gcode_report(package: str, result: str | None = None, expect_settings: str | None = None):
        from ..gcode import evidence
        argv = ["inspect", str(ws.resolve(package))]
        argv += ["--result", opt(result)] if result else []
        argv += ["--expect-settings", opt(expect_settings)] if expect_settings else []
        return _run_main(evidence.main, argv)

    def _layer_render(package: str, output_dir: str, layers: str | None = None):
        from ..gcode import evidence
        argv = ["render", str(ws.resolve(package)), "--output-dir", str(ws.writable(output_dir + "/x").parent)]
        argv += ["--layers", layers] if layers else []
        return _run_main(evidence.main, argv)

    def _approval_bundle(package: str, output_dir: str, result: str | None = None, expect_settings: str | None = None):
        from ..gcode import evidence
        argv = ["bundle", str(ws.resolve(package)), "--output-dir", str(ws.writable(output_dir + "/x").parent)]
        argv += ["--result", opt(result)] if result else []
        argv += ["--expect-settings", opt(expect_settings)] if expect_settings else []
        return _run_main(evidence.main, argv)

    def _config3mf(package: str, output: str):
        from ..threemf import config3mf
        return _run_main(config3mf.main, [str(ws.resolve(package)), str(ws.writable(output))])

    def _tolerance(measured_mm: float, **kw):
        return ct.ToleranceStack(measured_mm=measured_mm, **kw).resolve()

    def _rules(topics: list[str] | None = None):
        return krules.rules_for(topics, for_agent=True)

    def _doc(name: str):
        return krules.read_doc(name, for_agent=True)

    def _bom(bom: list):
        return inv.check_bom(bom) | {"inventory": "empty", "guidance": "Check private stock locally with p3d inventory."}

    def _write(path: str, content: str):
        target = ws.writable(path)
        if target.exists():
            raise FileExistsError(f"{path} exists; choose a new name (sources and prior versions are preserved)")
        with target.open("x", encoding="utf-8") as stream:
            stream.write(content)
        return {"written": source_record(target)}

    def _openscad(scad: str, output: str, defines: dict | None = None):
        from ..tools import openscad
        res = openscad.export(str(ws.resolve(scad)), str(ws.writable(output)), str(ws.root), cfg, defines)
        return res.summary()

    def _slice(project: str, plate: int = 0):
        from ..tools import bambu_studio
        out = ws.writable("work/slice/x").parent
        return bambu_studio.slice_project(str(ws.resolve(project)), str(out), str(ws.writable("work/bambu-datadir/x").parent),
                                          plate, cfg)

    def _build3mf(job: str, output: str):
        from ..threemf.project_builder import BuildError, build_project
        job_p = ws.resolve(job)
        spec = json.loads(job_p.read_text(encoding="utf-8"))
        refs = [spec.get("settings", "")] + [p.get("mesh", "") for o in spec.get("objects") or [] for p in o.get("parts") or []]
        for ref in refs:  # every file the job points at must stay inside the task workspace
            ws.resolve(str(ref if Path(ref).is_absolute() else (job_p.parent / ref).relative_to(ws.root)))
        try:
            r = build_project(str(job_p), str(ws.writable(output)))
        except BuildError as exc:
            return {"built": False, "problems": exc.problems}
        return {k: r[k] for k in ("output", "plates", "layout", "settings_diff", "warnings", "bed_contact", "roundtrip")}

    def _assemble(project: str):
        from ..assembly.pipeline import assemble_project
        out = ws.writable(f"work/assemble-{Path(project).stem}/x").parent
        r = assemble_project(str(ws.resolve(project)), str(out), preview=True, log=lambda *a: None)
        return assemble_summary(r, str(out / "assembly-report.json"))

    def _layers(project: str, plate: int | None = None):
        from ..assembly.pipeline import analyse_project_layers
        r = analyse_project_layers(str(ws.resolve(project)), plates=[plate] if plate else None, log=lambda *a: None)
        return {"evidence_label": r["evidence_label"], "volumes": [
            {k: v[k] for k in ("plate", "name", "first_layer_area_mm2", "floating_island_count",
                               "overhang_area_mm2_beyond_threshold", "thin_feature_area_mm2", "verdict")} for v in r["volumes"]]}

    P = lambda **props: {"type": "object", "properties": props, "additionalProperties": False}  # noqa: E731
    s = {"type": "string"}
    schema = [
        ("mesh_report", "Dimensions and topology of STL/OBJ/PLY/3MF (level 2-3). Never modifies the file.", P(path=s), ["path"], _mesh_report),
        ("compare_meshes", "Quantify change between two meshes (level 4).", P(before=s, after=s), ["before", "after"], _compare),
        ("three_mf_report", "3MF archive members, hashes, model counts; optionally compare with another 3MF (metadata preservation).",
         P(path=s, compare_with=s), ["path"], _3mf_report),
        ("assembly_report", "Bambu 3MF object bounds and whether saved assembly offsets form a coherent rest pose.", P(path=s), ["path"], _assembly),
        ("bed_contact", "Real horizontal bed-contact area per volume (not bounding-box contact).", P(path=s, bed_z={"type": "number"}), ["path"], _bed),
        ("verify", "Run the seven-level verification ladder; returns per-level status and the honest evidence statement. "
         "native_slice=true also runs Bambu --info and an isolated slice of the source project.",
         P(source=s, before=s, gcode=s, render={"type": "boolean"}, contract={"type": "array", "items": {"type": "object"}},
           expect_sha256=s, result=s, expect_settings=s, control_gcode=s,
           allow_metadata_change={"type": "array", "items": s}, expect_bodies={"type": "integer"},
           native_slice={"type": "boolean"}, plate={"type": "integer"}),
         ["source"], _ladder),
        ("mating_plane", "Signed separation/overlap of broad faces along a seating normal (planar joints): proves a "
         "joint is seated rather than touching at a sidewall.",
         P(parent=s, child=s, axis={"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
           max_separation={"type": "number"}, max_overlap={"type": "number"}, target_overlap={"type": "number"}),
         ["parent", "child", "axis"], _mating),
        ("gcode_report", "Verify a .gcode(.3mf): CRC/MD5, hash, effective CONFIG_BLOCK, tools, features, slice "
         "result; expect_settings is a JSON file of outcome-controlling settings to assert.",
         P(package=s, result=s, expect_settings=s), ["package"], _gcode_report),
        ("layer_render", "Render exact filament- and feature-coloured toolpath layers (critical layers by default).",
         P(package=s, output_dir=s, layers=s), ["package", "output_dir"], _layer_render),
        ("approval_bundle", "Create the hash-bound, non-authorizing approval evidence bundle for one exact package.",
         P(package=s, output_dir=s, result=s, expect_settings=s), ["package", "output_dir"], _approval_bundle),
        ("config_3mf", "Derive Studio's model-free config 3MF from a sliced .gcode.3mf (exact settings kept).",
         P(package=s, output=s), ["package", "output"], _config3mf),
        ("tolerance_stack", "Resolve a fit dimension from measured value + uncertainty + clearance; refuses double compensation.",
         {"type": "object", "properties": {"measured_mm": {"type": "number"}, "measurement_uncertainty_mm": {"type": "number"},
                                           "intended_clearance_mm": {"type": "number"}, "feature": {"type": "string", "enum": ["hole", "pin"]}},
          "required": ["measured_mm"]}, ["measured_mm"], _tolerance),
        ("rules", "Look up the accumulated learned defaults, optionally filtered by topic.",
         P(topics={"type": "array", "items": {"type": "string", "enum": list(krules.TOPICS)}}), [], _rules),
        ("read_reference", "Read one of the listed public reference documents.",
         P(name={"type": "string", "enum": krules.list_docs()}), ["name"], _doc),
        ("check_bom", "Check a component BOM with empty stock. Personal stock is only available through the local CLI.",
         P(bom={"type": "array", "items": {"type": "object"}}), ["bom"], _bom),
        ("write_file", "Create a NEW text file (e.g. a .scad source) under work/ or outputs/. Never overwrites.",
         P(path=s, content=s), ["path", "content"], _write),
        ("openscad_export", "Export a .scad to STL/3MF/PNG via the pinned OpenSCAD runner (hard warnings fail).",
         P(scad=s, output=s, defines={"type": "object"}), ["scad", "output"], _openscad),
        ("assemble_project", "Solve a plate-layout Bambu project into its assembled pose, validate contact/penetration, "
         "and write an assembled-preview 3MF (not a print file).", P(project=s), ["project"], _assemble),
        ("layer_analysis", "Native geometric layer analysis per printed part: first-layer area, mid-air starts, overhangs, "
         "sub-line-width regions. Not a slicer; no supports/G-code.", P(project=s, plate={"type": "integer"}), ["project"], _layers),
        ("build_project_3mf", "Build a Bambu project 3MF in-engine from a job JSON (meshes, per-part filament "
         "slot, orientation, plates, declared setting overrides on an accepted settings template). Validates bed fit, "
         "spacing and height, re-reads every vertex, reports bed contact. Output must be under work/ or outputs/.",
         P(job=s, output=s), ["job", "output"], _build3mf),
        ("native_slice", "Isolated Bambu Studio slice of a 3MF project with result.json acceptance checks.",
         P(project=s, plate={"type": "integer"}), ["project"], _slice),
    ]
    tools, handlers = [], {}
    for name, desc, props, required, fn in schema:
        input_schema = dict(props)
        if required:
            input_schema["required"] = required
        tools.append({"name": name, "description": desc, "input_schema": input_schema})
        handlers[name] = fn
    return tools, handlers


MAX_TOOL_CHARS = 60_000
# the verdict of an assembly, always passed to the model whole; the bulky evidence after it is summarised to fit
ASSEMBLY_VERDICT = ("accepted", "status", "method", "reason", "rejected_because", "failures", "judgment_items",
                    "unattached", "preview", "diagnostic_preview", "preview_unavailable_reason")
ASSEMBLY_EVIDENCE = ("graph", "graph_stage", "outliers", "penetration_audit", "open_meshes_not_auditable")


def _shrink(value, items: int, chars: int):
    """``value`` with every list and mapping cut to its first ``items`` entries and every string to ``chars``
    characters, each cut saying how much it left out, so the result is still valid JSON."""
    if isinstance(value, dict):
        kept = {str(k): _shrink(v, items, chars) for k, v in list(value.items())[:items]}
        return kept | {"...": f"{len(value) - items} more entries omitted"} if len(value) > items else kept
    if isinstance(value, (list, tuple)):
        kept = [_shrink(v, items, chars) for v in value[:items]]
        return kept + [f"... {len(value) - items} more omitted"] if len(value) > items else kept
    if isinstance(value, str) and len(value) > chars:
        return value[:chars] + f"... ({len(value) - chars} more characters omitted)"
    return value


def fit_json(value, limit: int = MAX_TOOL_CHARS, keep: tuple = ()) -> str:
    """``value`` as JSON of at most ``limit`` characters: when too long, its lists and strings are shortened step by
    step (top-level keys in ``keep`` last of all), never cut mid-document."""
    text = json.dumps(value, default=str)
    if len(text) <= limit:
        return text
    value = json.loads(text)                        # plain JSON types from here on
    whole = {k: v for k, v in value.items() if k in keep} if isinstance(value, dict) else {}
    steps = ((50, 2000), (20, 1000), (10, 500), (5, 200), (2, 100), (0, 100))
    for items, chars in steps:                      # first the rest, keeping the ``keep`` keys whole
        if not whole:
            break
        short = {k: (v if k in whole else _shrink(v, items, chars)) for k, v in value.items()}
        text = json.dumps(short | {"output_shortened": True})
        if len(text) <= limit:
            return text
    for items, chars in steps:
        text = json.dumps(_shrink(value, items, chars) | {"output_shortened": True} if isinstance(value, dict)
                          else _shrink(value, items, chars))
        if len(text) <= limit:
            return text
    if whole:                                       # the ``keep`` keys alone, the rest named as left out
        rest = sorted(k for k in value if k not in whole)
        for kept in (whole, *(_shrink(whole, items, chars) for items, chars in steps)):
            text = json.dumps(kept | {"omitted": rest, "output_shortened": True})
            if len(text) <= limit:
                return text
    return json.dumps({"output_shortened": True, "error": f"result too large to return ({len(text)} characters)"})


def assemble_summary(report: dict, report_path: str) -> dict:
    """What the ``assemble_project`` tool gives the model: the verdict (status, judgment items and failures, so an
    unaccepted result says why), then the evidence, with the full report's path."""
    out = {k: report[k] for k in ASSEMBLY_VERDICT if k in report}
    out.setdefault("preview", None)
    out["report"] = report_path
    return out | {k: report[k] for k in ASSEMBLY_EVIDENCE if k in report}


def dispatch(handlers: dict, name: str, arguments: dict) -> tuple[str, bool]:
    """Run a tool; return (json_text, is_error). Errors are returned to the model, not raised."""
    try:
        if name not in handlers:
            raise KeyError(f"unknown tool {name!r}")
        keep = ASSEMBLY_VERDICT + ("report",) if name == "assemble_project" else ()
        return fit_json(handlers[name](**arguments), keep=keep), False
    except Exception as exc:  # noqa: BLE001 - the provider boundary strips exception details
        return f"{type(exc).__name__}: {exc}", True
