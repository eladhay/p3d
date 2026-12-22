"""End-to-end: Bambu project -> solved assembly -> validation -> assembled preview 3MF; and per-plate layer analysis."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..fsutil import emit_json
from ..telemetry import peak_mb as _peak_mb, stamp as _stamp
from ..threemf.bambu_project import BambuProject
from .solver import AssemblySolver
from .params import GraphParams, active, group, using

PHOTO = group("photos")
TREE = group("tree")
WHOLE = group("whole")

# a checkpoint's ``incomplete`` ranks below every verdict: no comparison of results can ever prefer it
STATUS_RANK = {"incomplete": -1, "unsolved": 0, "failed": 1, "needs_judgment": 2, "solved": 3}


def _choice_rank(gr: dict) -> int:
    """The graph result's rank when choosing between it and the stage before it: a tree whose only judgment item is
    its untrusted joints ranks as solved there, so the bar the verdict sets for a joint never hands the result back
    to a placement the graph improved on. The verdict itself still says needs_judgment."""
    rest = [j for j in gr.get("judgment_items", []) if j != gr.get("untrusted_item")]
    if gr.get("status") == "needs_judgment" and gr.get("untrusted_item") and not rest and not gr.get("unattached"):
        return STATUS_RANK["solved"]
    return STATUS_RANK[gr["status"]]


def _graph_wins(gr: dict, placement_status: str) -> bool:
    """Whether the graph's tree replaces the placement: it ranks higher (``_choice_rank``), or as high when the graph
    found the saved view to be a layout (its parts lying in each other: ``root_report.layout``), which is no
    assembly, so a placement that trusts it wins no tie."""
    rank, other = _choice_rank(gr), STATUS_RANK[placement_status]
    return rank > other or (rank == other and bool((gr.get("root_report") or {}).get("layout")))


class Checkpoint:
    """``assembly-report.json`` rewritten atomically as each stage starts: a run killed for memory or time keeps
    what the finished stages decided and how long each took (``stages``), under ``status: incomplete`` and
    ``accepted: false`` with the stage it was in (``stage``). Only ``done`` writes a verdict."""

    def __init__(self, out: Path, t0: float, log=lambda *a: None):
        self.path, self.t0, self.log = out / "assembly-report.json", t0, log
        self.stages: list[dict] = []
        self.known: dict = {}
        self.params = active().record()        # the params in force: their hash (and values when not the defaults)

    def _close(self) -> None:
        if self.stages and "seconds" not in self.stages[-1]:
            self.stages[-1]["seconds"] = round(time.time() - self.t0 - self.stages[-1]["started_s"], 1)

    def __call__(self, stage: str, **known) -> None:
        self._close()
        self.stages.append({"stage": stage, "started_s": round(time.time() - self.t0, 1), "peak_mb": _peak_mb()})
        self._write(known, self.stages[-1]["started_s"])

    def note(self, **known) -> None:
        """Progress within the current stage (no new stage): the checkpoint is rewritten with ``known`` added."""
        if self.stages:
            self._write(known, round(time.time() - self.t0, 1))

    def _write(self, known: dict, elapsed: float) -> None:
        stage = self.stages[-1]["stage"]
        self.known.update({k: v for k, v in known.items() if k not in ("status", "accepted", "stage", "stages")})
        doc = {**self.known, "status": "incomplete", "accepted": False, "stage": stage, "stages": self.stages,
               "elapsed_seconds": elapsed, "params": self.params}
        try:
            emit_json(doc, self.path)
        except (TypeError, ValueError) as exc:       # serialised before the write: the last checkpoint stays whole
            self.log(f"checkpoint in {stage} not written: {exc}")

    def done(self, report: dict) -> dict:
        self._close()
        report["stages"] = self.stages
        report["elapsed_seconds"] = round(time.time() - self.t0, 1)
        report["params"] = self.params
        emit_json(report, self.path)
        return report


def assemble_project(path: str, out_dir: str, preview: bool = True, audit: bool = True, log=print,
                     effort: str = "normal", diagnostic_preview: bool = False,
                     graph_out: Optional[str] = None, params=None) -> dict:
    """One engine, in stages, each working only on what the stage before it left open:

    1. placement: the saved assembly view decoded into rigid groups (or, without one, the loose parts against the
       largest), placed by evidence and search (``grouped.assemble_grouped``); a plate layout with neither has its
       authoring frames recovered instead (``solver.AssemblySolver``);
    2. assembly graph: when placement is not accepted, the parts are re-attached as a tree of evidence-backed
       joints, cut faces, rods and resting contacts from the trusted core of the saved frame, or from the largest
       part when no saved frame relates two parts (``graph.assemble_graph``); its result replaces the placement
       only when its verdict is better.

    ``graph_out``: write the assembly graph there (``graph.json`` and ``graph.html``) for troubleshooting; when
    the graph stage does not run, ``graph.json`` says why. ``params``: the engine's thresholds (a ``GraphParams``
    or a JSON file of them); None reads the file ``P3D_GRAPH_PARAMS`` names, else the defaults. The report records
    their hash (``params``)."""
    if diagnostic_preview and not preview:
        raise ValueError("diagnostic_preview requires preview=True")
    with using(GraphParams.resolve(params)):
        return _assemble_project(path, out_dir, preview, audit, log, effort, diagnostic_preview, graph_out)


def _assemble_project(path: str, out_dir: str, preview: bool, audit: bool, log, effort: str,
                      diagnostic_preview: bool, graph_out: Optional[str]) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = _stamp(log, t0)
    cp = Checkpoint(out, t0, stamp)
    cp("load", source={"path": str(Path(path).resolve())})   # also replaces an earlier run's verdict at once
    full = BambuProject(path, include_modifiers=True)
    stamp(f"loaded {len(full.volumes)} volumes, {sum(len(v.mesh.faces) for v in full.volumes)} faces")
    from .plates import split_plates
    split_plates(full, log=stamp)
    cp("placement", source=full.record)
    gdir = Path(graph_out) if graph_out else None
    from .grouped import assemble_grouped
    g = assemble_grouped(full, log=stamp, effort=effort, checkpoint=cp) if full.saved_assembly else None
    if g is None and _needs_loose_path(full):
        cp("placement (loose parts)")
        g = assemble_grouped(full, log=stamp, effort=effort, loose=True, checkpoint=cp)
    if g is None:
        return _recover_authoring_frames(path, out, preview, audit, log, t0, diagnostic_preview, cp,
                                         full=full, gdir=gdir)
    report = {"source": full.record, **{k: v for k, v in g.items() if k not in ("poses", "volume_poses")},
              "poses": {str(k): p.tolist() for k, p in g["poses"].items()},
              "volume_poses": {f"{o}:{pid}": p.tolist() for (o, pid), p in g["volume_poses"].items()},
              "accepted": g["status"] == "solved"}
    shown = {"poses": g["poses"], "volume_poses": g["volume_poses"], "missing": [], "fallback": {}}
    # the whole-model checks judge placement before the stage choice: a placement they find wrong goes on to the
    # graph like any other unaccepted one
    scene = any(gr_.get("convention") == "source" for gr_ in (g.get("decode") or {}).get("groups", []))
    _judge_whole(report, full, shown, log=stamp, turnable=scene)
    cp("placement result", placement={k: report[k] for k in ("method", "status", "groups", "ambiguous_groups",
                                                             "judgment_items", "failures", "seconds") if k in report})
    split = sorted((g.get("decode") or {}).get("split_objects") or {})
    if report["accepted"]:
        _graph_skipped(gdir, "placement solved every part; the assembly graph had nothing to repair")
    elif split:
        # the graph's nodes are objects: an object whose parts are separate prints (placed one by one above) would
        # be one rigid node there, its pieces never attached or checked
        why = f"objects {split} are separate prints the assembly graph cannot attach one by one"
        stamp(f"placement: {report['status']}; {why}: the placement is kept")
        _graph_skipped(gdir, why)
        report["graph_stage"] = {"status": "not run", "reason": why}
    else:
        stamp(f"placement: {report['status']}; re-attaching the parts as an assembly graph")
        cp("assembly graph")
        # placement's surface indexes, pieces and pockets are of its own body frames, never the graph's posed parts:
        # drop them and return what placement freed, so the graph starts from what is still held, not placement's peak
        from ..mesh.distance import clear_index_cache
        from ..telemetry import release_memory
        from .recess import clear_caches
        clear_index_cache()
        clear_caches()
        release_memory()
        stamp("placement memory released")
        gr, gshown = _graph_stage(full, path, log, t0, gdir, audit, cp=cp,
                                  carried=g.get("unresolved_cuts", []))
        _judge_whole(gr, full, gshown, log=stamp, turnable=_rooted_in_source(full, gr, gshown))
        placement = {k: report[k] for k in ("method", "status", "groups", "ambiguous_groups", "judgment_items",
                                            "failures") if k in report}
        if _graph_wins(gr, report["status"]):
            stamp(f"assembly graph: {gr['status']} (placement: {report['status']}): the graph's tree is kept")
            report, shown = {**gr, "placement": placement}, gshown
        else:
            stamp(f"assembly graph: {gr['status']} (placement: {report['status']}): the placement is kept")
            report["graph_stage"] = {k: gr[k] for k in ("status", "root", "root_report", "tree", "agreeing", "unattached", "spare_variants", "loose",
                                                         "judgment_items", "failures", "joined_collisions",
                                                         "close_alternatives", "photos", "reason", "graph_files")
                                         if k in gr}
    if preview:
        cp("preview export")
        _write_preview(report, full, path, out, diagnostic_preview, **shown, log=stamp)
    return cp.done(report)


def _rooted_in_source(project, report: dict, shown: Optional[dict]) -> bool:
    """Whether an assembly graph's tree is posed in the source scene's frame: every root part sits where its
    recorded source offset puts it (either reading: the offset alone, or after the volume matrix). Only then may a
    tree that lies on its side be turned Y-up, as the modelling scene it came from may be."""
    poses = (shown or {}).get("poses") or {}
    root = report.get("root") or []
    if not root:
        return False
    vols: dict = {}
    for v in project.volumes:
        if v.is_model:
            vols.setdefault(v.object_id, []).append(v)
    for o in root:
        if o not in poses or not vols.get(o) or any(v.source_offset is None for v in vols[o]):
            return False
        P = np.asarray(poses[o], float)
        for v in vols[o]:
            T = np.eye(4)
            T[:3, 3] = v.source_offset
            readings = [T @ np.linalg.inv(v.component_matrix), T @ v.volume_matrix @ np.linalg.inv(v.component_matrix)]
            if not any(float(np.abs(P - R).max()) <= 1e-3 for R in readings):
                return False
    return True


Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])    # +Y becomes +Z
AXIS_UP = (("+Y", Y_UP),
           ("-Y", np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])),
           ("+X", np.array([[0.0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])),
           ("-X", np.array([[0.0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])),
           ("-Z", np.array([[1.0, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])))


def _judge_whole(report: dict, project, shown: Optional[dict], object_level: bool = True, log=None,
                 turnable: bool = False) -> None:
    """The whole-model checks (``whole.whole_model_items``: does it stand, are its flat faces covered) on a
    result with every model part placed (``shown``: its ``poses`` and ``volume_poses``): what they find is a
    judgment item, so a solved result becomes needs_judgment. ``object_level``: poses apply before each volume's
    component matrix (else to the mesh). ``turnable``: the result is built on recorded source offsets (a source-offset
    unit, or authoring-frame recovery), whose up
    axis is the modelling tool's (Z or Y): when it does not stand Z-up but stands Y-up, it is turned Y-up (every
    pose in ``shown`` and the report), recorded as ``up_axis``."""
    shown = shown or {}
    poses, volume_poses = shown.get("poses") or {}, shown.get("volume_poses") or {}
    if report.get("status") not in ("solved", "needs_judgment") or not (poses or volume_poses):
        return
    from ..mesh.model import Mesh
    from .whole import stands, whole_model_items
    def pose(v, P):
        return P @ v.component_matrix if object_level else P

    solids: dict = {}
    for v in project.volumes:
        if not v.is_model:
            continue
        if (v.object_id, v.part_id) in volume_poses:  # a separately placed piece of a split object is its own part
            key, P = (v.object_id, v.part_id), volume_poses[(v.object_id, v.part_id)] @ v.component_matrix
        elif v.object_id in poses:
            key, P = v.object_id, pose(v, poses[v.object_id])
        else:
            return                                      # a part not placed: the whole is not there to judge
        solids.setdefault(key, []).append(v.mesh.copy().apply_transform(np.asarray(P, float)))
    solids = {k: Mesh.concatenate(ms) for k, ms in solids.items()}
    # an object's negative volumes cut each of its placed parts, under that part's own pose
    cuts: dict = {k: [] for k in solids}
    for v in project.volumes:
        if v.subtype != "negative_part":
            continue
        for k in solids:
            if k == v.object_id and v.object_id in poses:
                P = pose(v, poses[v.object_id])
            elif isinstance(k, tuple) and k[0] == v.object_id:
                P = volume_poses[k] @ v.component_matrix
            else:
                continue
            cuts[k].append(v.mesh.copy().apply_transform(np.asarray(P, float)))
    st = stands(solids, cuts)

    def turn_up(turn, axis):
        nonlocal solids, cuts
        solids = {k: m.copy().apply_transform(turn) for k, m in solids.items()}
        cuts = {k: [m.copy().apply_transform(turn) for m in ms] for k, ms in cuts.items()}
        shown["poses"] = {o: turn @ np.asarray(P, float) for o, P in poses.items()}
        shown["volume_poses"] = {k: turn @ np.asarray(P, float) for k, P in volume_poses.items()}
        if "poses" in report:
            report["poses"] = {str(o): P.tolist() for o, P in shown["poses"].items()}
        if report.get("volume_poses"):
            report["volume_poses"] = {f"{o}:{pid}": P.tolist() for (o, pid), P in shown["volume_poses"].items()}
        # a result rooted in the source scene is in its frame; any other (a graph rooted on its largest part) only
        # in the result's own frame before this turn
        frame = "the source scene's frame" if turnable else "the result's own frame before this turn"
        report["up_axis"] = {
            "axis": axis, "turn": turn.tolist(), "turned": ["poses", "volume_poses", "whole_model", "preview"],
            "source_frame": "every other position, rotation, centre or transform in this report (groups, holes, "
                            f"graph edges) is in {frame}: apply 'turn' to bring it upright"}
        if log:
            log(f"whole model: turned upright ({axis})")

    if turnable and not st["stands"]:
        turned = {k: m.copy().apply_transform(Y_UP) for k, m in solids.items()}
        turned_cuts = {k: [m.copy().apply_transform(Y_UP) for m in ms] for k, ms in cuts.items()}
        st_turned = stands(turned, turned_cuts)
        if st_turned["stands"]:
            turn_up(Y_UP, "+Y of the source scene (it stands that way, not Z-up)")
            st = st_turned
    elif st["stands"] and st["tilt_deg"] > WHOLE.level_deg:
        # it stands only tipped over: a scene modelled with another axis up (a sculpting tool's -Y) stands level
        # on its base once that axis is turned up. Whatever the result's frame, only how it is shown changes
        level = []
        for axis, turn in AXIS_UP:
            st_turned = stands({k: m.copy().apply_transform(turn) for k, m in solids.items()},
                               {k: [m.copy().apply_transform(turn) for m in ms] for k, ms in cuts.items()})
            if st_turned["stands"] and st_turned["tilt_deg"] <= WHOLE.level_deg:
                level.append((st_turned["com_margin_mm"], axis, turn, st_turned))
        if level:
            _, axis, turn, st_turned = max(level, key=lambda x: x[0])
            turn_up(turn, f"{axis} of {'the source scene' if turnable else 'the result'} (it stands level that way; "
                          f"Z-up it stands only tipped {st['tilt_deg']} deg)")
            st = st_turned
    items, measured = whole_model_items(solids, cuts, st)
    report["whole_model"] = measured
    if log:
        log(f"whole model: stands {measured['stands']}; flat faces {measured['flat_faces']}")
    if items:
        report["judgment_items"] = list(report.get("judgment_items") or []) + items
        if report["status"] == "solved":
            report["status"], report["accepted"] = "needs_judgment", False


def _write_preview(report: dict, project, path: str, out: Path, diagnostic_preview: bool, poses: dict,
                   volume_poses: Optional[dict] = None, missing: Optional[list] = None,
                   fallback: Optional[dict] = None, object_level: bool = True, log=None,
                   spares: Optional[list] = None) -> None:
    """The assembled preview: a regular, printable one whenever every part is placed and the result did not fail,
    whatever its verdict (a ``needs_judgment`` result a person accepts can be sliced as written). With
    ``diagnostic_preview`` an unaccepted result also gets a non-printable diagnostic preview when it shows
    something the regular one cannot: parts without a placement shown at ``fallback`` (documented in the report),
    never silently left out, or ``spares`` (spare variants, left out of the assembly) at their ``fallback`` pose.
    It is ``report["preview"]`` when there is no regular preview, else ``report["diagnostic_preview"]``."""
    missing, spares = missing or [], spares or []
    if not (poses or volume_poses):
        return
    regular = not missing and report["status"] != "failed"
    diagnostic = diagnostic_preview and not report["accepted"] and (not regular or bool(spares))
    if missing and not diagnostic:
        report["preview_unavailable_reason"] = f"parts not attached to the assembly: {missing}"
    from ..threemf.assembled_writer import write_assembled
    extra = {"volume_poses": volume_poses} if volume_poses else {}

    def write(diag: bool) -> dict:
        shown = fallback or {}
        if not diag:
            shown = {o: p for o, p in shown.items() if o not in spares}
        label = "diagnostic unaccepted preview" if diag else "assembled preview"
        suffix = "-diagnostic-preview.3mf" if diag else "-assembled-preview.3mf"
        return write_assembled(project, {**shown, **poses}, str(out / (Path(path).stem + suffix)),
                               object_level=object_level, **extra,
                               title=f"{Path(path).stem} {label} (not a print file)",
                               printable=not diag, log=log)

    if regular:
        report["preview"] = write(False)
    if diagnostic:
        shown = write(True)
        shown["purpose"] = "diagnostic_unaccepted"
        if missing:
            shown["unattached_shown_at"] = {"parts": missing, "pose": "decoded saved frame"}
        if spares:
            shown["spare_variants_shown_at"] = {"parts": spares, "pose": "decoded saved frame"}
        report["diagnostic_preview" if regular else "preview"] = shown


def _graph_skipped(gdir: Optional[Path], why: str) -> None:
    """``--graph-out`` asked for the graph: say why there is none rather than leave the folder empty."""
    if gdir:
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "graph.json").write_text(json.dumps({"graph_stage": "not run", "reason": why}, indent=1))
        (gdir / "graph.html").unlink(missing_ok=True)       # an earlier run's drawing would read as this one's


def _recover_authoring_frames(path: str, out: Path, preview: bool, audit: bool, log, t0: float,
                              diagnostic_preview: bool, cp: Optional[Checkpoint] = None, full=None,
                              gdir: Optional[Path] = None) -> dict:
    """Placement for a plate layout with one model volume per object and recorded source offsets. ``full``: the
    project with its modifiers; when given, a recovery that is not accepted goes on to the assembly graph, rooted
    on the largest part (``_graph_repair``)."""
    cp = cp or Checkpoint(out, t0)
    cp("authoring-frame recovery")
    project = full.without_modifiers() if full is not None else BambuProject(path)     # one copy of the meshes
    vols = {v.object_id: v for v in project.volumes}
    if len(vols) != len(project.volumes):
        raise ValueError("assembly solver expects one model volume per object (a plate-layout project)")
    if all(v.source_offset is None for v in vols.values()):
        # no saved arrangement usable, no loose-part solution, and no recorded authoring frames: nothing to recover
        report = {"source": project.record, "accepted": False, "status": "unsolved",
                  "reason": "no saved assembly, no loose-part solution and no recorded source offsets"}
        if full is None:
            return cp.done(report)
        report, shown = _graph_repair(full, path, log, t0, gdir, audit, cp, report, {"poses": {}},
                                      "authoring-frame recovery")
        if preview and shown["poses"]:
            cp("preview export")
            _write_preview(report, full, path, out, diagnostic_preview, **shown, log=_stamp(log, t0))
        return cp.done(report)
    solver = AssemblySolver({k: v.mesh for k, v in vols.items()}, {k: v.source_offset for k, v in vols.items()},
                            {k: v.volume_matrix for k, v in vols.items()}, {k: v.name for k, v in vols.items()},
                            log=_stamp(log, t0))
    sol = solver.solve()
    cp("penetration audit" if audit else "authoring-frame verdict", graph=sol.graph,
       poses={str(k): p.tolist() for k, p in sol.poses.items()})
    report = {
        "source": project.record,
        "graph": sol.graph,
        "frame_evidence": {f"{vols[k].name}#{k}": v for k, v in sol.frame_evidence.items()},
        "outliers": {f"{vols[k].name}#{k}": r for k, r in sol.outliers.items()},
        "poses": {str(k): p.tolist() for k, p in sol.poses.items()},
    }
    if audit:
        report["penetration_audit"] = solver.penetration_audit(sol.poses, sol.validation["edges"])
        report["open_meshes_not_auditable"] = sorted(vols[k].name for k in vols if not solver.closed(k))
    connected = sol.graph["after"]["components"] == 1
    unsolved = sorted(n for n, r in report["outliers"].items() if r.get("status") != "solved")
    # the same overlap rule as placement: up to three line widths is modelled interference (a fit to check when
    # assembling), deeper is a collision
    from .grouped import print_tolerances
    tol = print_tolerances(project.settings)
    limit = 3 * tol["line_width_mm"]
    audit_rows = report.get("penetration_audit") or []
    collisions = [r for r in audit_rows if r["max_depth_mm"] > limit]
    report["print_tolerances"] = tol
    report["judgment_items"] = [f"{r['part']} inside {r['inside']}: up to {r['max_depth_mm']} mm on "
                                f"{100 * r['fraction']:.2f}% of samples (within {limit:.2f} mm, three line widths: "
                                "modelled interference) - check this fit when assembling"
                                for r in audit_rows if r["max_depth_mm"] <= limit]
    reasons = []
    if not connected:
        reasons.append(f"contact graph has {sol.graph['after']['components']} components (parts not all connected)")
    if unsolved:
        reasons.append(f"parts without a solved placement: {unsolved}")
    if collisions:
        reasons.append("penetration audit found parts inside others deeper than three line widths "
                       f"({limit:.2f} mm): " + ", ".join(f"{r['part']} inside {r['inside']} {r['max_depth_mm']} mm"
                                                       for r in collisions))
    report["failures"] = reasons
    report["status"] = "failed" if reasons else ("needs_judgment" if report["judgment_items"] else "solved")
    report["accepted"] = report["status"] == "solved"
    if reasons:
        report["rejected_because"] = "; ".join(reasons)
    # the recovered poses are the source scene's own frame, which may be Y-up; judged before the stage choice
    recovered = {"poses": sol.poses}
    _judge_whole(report, project, recovered, object_level=False, log=_stamp(log, t0), turnable=True)
    if full is not None and not report["accepted"]:
        report, shown = _graph_repair(full, path, log, t0, gdir, audit, cp, report, None,
                                      "authoring-frame recovery")
        if shown is not None:                       # the graph's tree is kept
            if preview:
                cp("preview export")
                _write_preview(report, full, path, out, diagnostic_preview, **shown, log=_stamp(log, t0))
            return cp.done(report)
    elif full is not None:
        _graph_skipped(gdir, "authoring-frame recovery solved every part; the assembly graph had nothing to repair")
    missing_poses = sorted(k for k, v in vols.items() if v.is_model and k not in sol.poses)
    if preview and diagnostic_preview and missing_poses:
        report["preview_unavailable_reason"] = f"model objects lack engine poses: {missing_poses}"
    if preview and not missing_poses:
        cp("preview export")
        _write_preview(report, project, path, out, diagnostic_preview, recovered["poses"], object_level=False,
                       log=_stamp(log, t0))
    return cp.done(report)


def _graph_repair(full, path: str, log, t0: float, gdir: Optional[Path], audit: bool, cp, report: dict,
                  shown: Optional[dict], stage: str) -> tuple[dict, Optional[dict]]:
    """Stage 2 after a placement stage that produced no saved-frame result (authoring-frame recovery): the
    assembly graph, which roots on the largest part when no saved frame relates two parts. Its result replaces
    ``report`` only when its verdict is better; otherwise ``report`` keeps it as ``graph_stage``. Returns the kept
    report and what its preview shows (``shown`` when the earlier result is kept)."""
    stamp = _stamp(log, t0)
    stamp(f"{stage}: {report['status']}; attaching the parts as an assembly graph")
    cp("assembly graph")
    # the recovery's surface indexes are of its own frames, never the graph's posed parts: drop them and return
    # what it freed, as after placement
    from ..mesh.distance import clear_index_cache
    from ..telemetry import release_memory
    from .recess import clear_caches
    clear_index_cache()
    clear_caches()
    release_memory()
    stamp(f"{stage} memory released")
    gr, gshown = _graph_stage(full, path, log, t0, gdir, audit, cp=cp)
    _judge_whole(gr, full, gshown, log=stamp, turnable=_rooted_in_source(full, gr, gshown))
    earlier = {"method": stage, **{k: report[k] for k in ("status", "failures", "judgment_items", "reason")
                                   if k in report}}
    if _choice_rank(gr) > STATUS_RANK[report["status"]]:
        stamp(f"assembly graph: {gr['status']} ({stage}: {report['status']}): the graph's tree is kept")
        return {**gr, "placement": earlier}, gshown
    stamp(f"assembly graph: {gr['status']} ({stage}: {report['status']}): the {stage} result is kept")
    report["graph_stage"] = {k: gr[k] for k in ("status", "root", "tree", "agreeing", "unattached", "spare_variants", "loose",
                                                 "judgment_items", "failures", "joined_collisions", "close_alternatives",
                                                 "photos", "reason", "graph_files") if k in gr}
    return report, shown


def _names_say(alt: dict) -> str:
    """Which of the two trees the parts' names favour (``names.relation``), when they favour one."""
    from .graph import _named
    named, chosen = _named(alt.get("named", 0)), _named(alt.get("chosen_named", 0))   # as the choice weighed them
    if named == chosen:
        return ""
    return " (part names favour " + ("that arrangement)" if named > chosen else "the chosen one)")


def _photo_judge(report: dict, project, path: str, poses: dict, moves: list, stamp) -> str:
    """The designer's photos (``photos.judge``) as evidence between the chosen tree and its close alternatives
    (``moves``: each alternative's moves on top of ``poses``). Records ``photos`` in the report and each
    alternative's photo scores; returns what the photos say, as a clause for the judgment item ("" when they say
    nothing: no pictures, or under PHOTO_FAVOUR_MIN usable ones). The photos favour an arrangement when it scores
    higher on every usable photo; the choice of tree stays the evidence's."""
    from .photos import hex_rgb, judge, model_pictures, painted
    pictures = model_pictures(path)
    if not pictures:
        report["photos"] = {"usable": 0, "reason": "the project carries no pictures of the model"}
        return ""
    if painted(path):
        report["photos"] = {"usable": 0, "reason": "colours are painted on faces: a part is not one filament colour"}
        return ""
    meshes, colours, of, cutters = {}, {}, {}, {}
    for v in project.volumes:
        if v.object_id not in poses or v.mesh is None:
            continue
        P = np.asarray(poses[v.object_id] @ v.component_matrix, float)
        if v.is_model:
            key = (v.object_id, v.part_id)
            meshes[key] = v.mesh.copy().apply_transform(P)
            colours[key] = hex_rgb(project.filament(v.extruder)["colour"] or "#808080")
            of.setdefault(v.object_id, []).append(key)
        elif v.subtype == "negative_part":            # cuts each of its object's parts, under the same pose
            cutters.setdefault(v.object_id, []).append(v.mesh.copy().apply_transform(P))
    alternatives = [None if m is None else {k: M for o, M in m.items() for k in of.get(o, [])} for m in moves]
    out = judge(path, meshes, colours, alternatives=alternatives, pictures=pictures,
                cutters={k: cutters[k[0]] for k in meshes if k[0] in cutters})
    stamp(f"photos: {out['usable']} of {len(pictures)} usable, first-fit score {out['score']}"
          + "".join(f"; alternative {a['parts']}: " + (f"{p['score']} against {p['chosen_score']} on the same "
                                                          f"{p['usable']} views" if p else "not compared")
                    for a, p in zip(report["close_alternatives"], out.get("alternatives", []))))
    report["photos"] = {k: out[k] for k in ("usable", "score", "photos", "palette")}
    said = []
    for a, p in zip(report["close_alternatives"], out.get("alternatives", [])):
        a["photos"] = p if p is not None else "not compared: the tree attaches other parts than the chosen one"
        if p is None or p["usable"] < PHOTO.photo_favour_min:
            continue
        pairs = list(zip(p["per_photo"], p["chosen_per_photo"]))
        if all(x > y for x, y in pairs):
            said.append(f"the designer's photos favour placing {a['parts']} elsewhere ({p['score']:.2f} against "
                        f"{p['chosen_score']:.2f} over {p['usable']} photos)")
        elif all(x < y for x, y in pairs):
            said.append(f"the designer's photos favour the chosen place of {a['parts']}")
    return " (" + "; ".join(said) + ")" if said else ""



def _overlap(c: dict) -> str:
    """How far an audited pair (``graph.audit_collisions``) overlaps: the share of the part's volume inside the
    other when the volume check found it (its surface may show nothing: one dowel laid on another), else of its
    surface, and how deep."""
    if "volume" in c:
        return f"{100 * c['volume']:.1f}% of its volume, surface up to {c['max_depth_mm']} mm"
    return f"{100 * c['share']:.1f}% of its surface, up to {c['max_depth_mm']} mm"

def _graph_stage(full, path: str, log, t0: float, gdir: Optional[Path], audit: bool = True,
                 cp: Optional[Checkpoint] = None, carried: Sequence = ()) -> tuple[dict, dict]:
    """Stage 2: the parts as a tree of evidence-backed attachments from the trusted core of the saved frame
    (``graph.assemble_graph``). Returns its report (no preview yet) and what a preview of it would show. Its
    verdict is checkpointed (``graph_stage``) before anything is drawn, so a run killed after it keeps it.
    ``carried``: placement's judgment items the graph does not check (cut connector pairs no rigid move meets,
    overlaps between imports joined into one saved frame); a solved or judged tree keeps them."""
    from .graph import (assemble_graph, bare_cut, empty_plug, own_score, riders, untrusted_joints,
                        unwitnessed, weak_edges)
    stamp = _stamp(log, t0)
    g = assemble_graph(full, log=stamp, export=str(gdir / "graph.json") if gdir else None, audit=audit,
                       progress=None if cp is None else lambda p: cp.note(graph_progress=p))
    poses = g["world"]
    report = {"source": full.record, "method": "assembly graph", "root": g["root"], "root_report": g["root_report"],
              "tree": g["edges"], "agreeing": g.get("agreeing", []), "unattached": g["unattached"], "spare_variants": g.get("spare_variants", []),
              "loose": g.get("loose", []),
              "poses": {str(k): p.tolist() for k, p in poses.items()}}
    if g.get("unsolved"):
        report.update({"status": "unsolved", "accepted": False, "reason": g["unsolved"]})
        if cp is not None:
            cp("assembly graph result", graph_stage={k: report[k] for k in ("status", "reason", "root", "tree",
                                                                          "unattached")})
        if gdir:
            report["graph_files"] = [str(gdir / "graph.json")]
            report["graph_html_unavailable"] = "no root to draw: " + g["unsolved"]
            (gdir / "graph.html").unlink(missing_ok=True)   # an earlier run's drawing would read as this one's
        return report, {"poses": {}}
    # every placed pair, root members included, is audited: the tree only checks the moves it makes
    # (audit=False skips that audit and its verdict: the report says the collisions were not checked)
    report["collisions"] = g["collisions"] if audit else "not_audited"
    report["failures"] = [f"{c['part']} inside {c['other']}: {_overlap(c)}"
                          for c in ((g["collisions"] or []) if audit else [])]
    weak = weak_edges(g["edges"])

    def carrying(e) -> str:
        """Name the other parts held to the root by this attachment alone."""
        held = riders(g["edges"], g["root"], e)
        return f", carrying {held}" if held else ""

    report["components"] = g["components"]
    report["open_meshes_not_auditable"] = g.get("open_meshes", [])
    report["judgment_items"] = []
    if g["unattached"]:   # the status alone does not say a part is missing: the judgment names them
        names = {v.object_id: v.object_name for v in full.volumes if v.is_model}
        report["judgment_items"].append("parts not attached (no attachment the tree could use; shown only in a "
                                        "diagnostic preview, where their saved frame put them): " + ", ".join(
                                            f"{o} ({names.get(o, '?')})" for o in g["unattached"]))
    if len(g["components"]) > 1:
        report["judgment_items"].append(f"placed parts form {len(g['components'])} separate pieces: {g['components']}")
    if weak:
        report["judgment_items"].append("attachments weaker than a solid joint: " + ", ".join(
            f"{e['child']} on {e['parent']} (" + (
                "a rod's end meeting no pocket, peg or flat face" if e["source"] == "bridge" else
                f"{e['source']} {own_score(e):.2f}"
                + (", flat faces only, no pocket or peg meeting across them, no second face" if bare_cut(e)
                   else ", its peg in no pocket" if empty_plug(e)
                   else ", a saved layout whose two witnesses the tree does not place by it" if unwitnessed(e)
                   else "")) + carrying(e) + ")"
            for e in weak))
    # joints strong enough to anchor the search but under the bar a joint needs to hold a part in the verdict
    # get their own item, which alone does not make the
    # placement's result preferable to this tree (``_choice_rank``)
    untrusted = untrusted_joints(g["edges"])
    if untrusted:
        report["untrusted_item"] = (f"joints under the {TREE.trusted_joint:.1f} a joint needs to hold a part on its own: "
                                    + ", ".join(f"{e['child']} on {e['parent']} (joint {own_score(e):.2f}"
                                                f"{carrying(e)})" for e in untrusted))
        report["judgment_items"].append(report["untrusted_item"])
    # a spare from a file of its own is the designer's alternative, reported under spare_variants but not a question
    judged = [v for v in g.get("spare_variants", []) if not v.get("own_file")]
    if judged:
        report["judgment_items"].append("left out as spare variants (alike in shape to a placed part their every "
                                        "seat would sink into): " + ", ".join(
                                            f"{v['part']} for {v['variant_of']}" for v in judged))
    if g.get("loose"):
        report["judgment_items"].append("left loose, to place by hand (no joint, cut or saved place ties them to "
                                        "anything, and no part is clearly their best resting place): "
                                        + ", ".join(map(str, g["loose"])))
    # the rows themselves stay in the report too, not only the sentence below (a reader or tool can check each fit)
    report["joined_collisions"] = (g.get("joined_collisions") or []) if audit else "not_audited"
    if audit and g.get("joined_collisions"):
        report["judgment_items"].append(
            "imports joined into one saved frame overlap where their saved offsets put them (check these fits when "
            "assembling): " + ", ".join(f"{c['part']} in {c['other']} " + (_overlap(c) if "volume" in c else
                                                                    f"{100 * c['share']:.1f}% up to {c['max_depth_mm']} mm")
                                        if "share" in c else
                                        f"{c['part']} / {c['other']} {100 * c['shared_volume']:.1f}% of one's "
                                        "volume inside the other (coincident solids?)"
                                        for c in g["joined_collisions"]))
    report["parted_faces"] = g.get("parted_faces", [])
    if report["parted_faces"]:
        report["judgment_items"].append(
            "matching cut faces left bare, at least one with an open pocket or peg (a cut never put back together): "
            + ", ".join(f"{p['part']} {p['face_mm2']:.0f} mm2 and {p['other']} {p['other_face_mm2']:.0f} mm2"
                        for p in report["parted_faces"]))
    report["close_alternatives"] = g.get("close_alternatives", [])
    if report["close_alternatives"]:
        report["judgment_items"].append(
            "another arrangement is about as well supported (parts placed elsewhere in a tree scoring within "
            "the margin): " + "; ".join(f"{a['parts']} at {a['score']:.2f} against {a['chosen_score']:.2f}"
                                        + _names_say(a) for a in report["close_alternatives"]))
        close_item = len(report["judgment_items"]) - 1
    if report["open_meshes_not_auditable"]:
        report["judgment_items"].append("open meshes (collisions with them cannot be audited): "
                                        + ", ".join(report["open_meshes_not_auditable"]))
    report["status"] = ("failed" if report["failures"] else
                        "needs_judgment" if g["unattached"] or weak or report["judgment_items"] else "solved")
    if carried and report["status"] in ("solved", "needs_judgment"):
        # the saved poses the graph keeps are as unverified as placement's: the judgment stays with either result
        report["judgment_items"] = report["judgment_items"] + list(carried)
        report["status"] = "needs_judgment"
    report["accepted"] = report["status"] == "solved"
    keep = ("status", "root", "tree", "agreeing", "unattached", "spare_variants", "loose", "judgment_items", "failures",
            "components", "parted_faces", "close_alternatives", "joined_collisions")
    if cp is not None:
        cp("assembly graph result", graph_stage={k: report[k] for k in keep})
    moves = g.get("close_moves") or []
    if report["close_alternatives"] and not any(m is not None for m in moves):
        report["photos"] = {"usable": 0, "reason": "no close tree attaches the same parts as the chosen one"}
    elif report["close_alternatives"]:
        # the photos are advisory and costly: judged after the verdict is checkpointed, then added to it
        favoured = _photo_judge(report, full, path, poses, moves, stamp)
        report["judgment_items"][close_item] += favoured
        if cp is not None:
            cp("assembly graph result", graph_stage={k: report[k] for k in keep + ("photos",)})
    if gdir:
        from .graph_view import write_graph_html
        doc = json.loads((gdir / "graph.json").read_text())
        names = {v.object_id: v.name for v in full.volumes if v.is_model}
        colours = {v.object_id: full.filament(v.extruder)["colour"] for v in full.volumes if v.is_model}
        why = {n["id"]: n["why_free"] for n in doc["nodes"]}
        report["graph_files"] = [str(gdir / "graph.json"), write_graph_html(
            str(gdir / "graph.html"), Path(path).stem, names, colours, g["W"], g["root"], g["node_world"], g["edges"],
            g["unattached"], doc["candidates"], why, doc.get("rejected_attachments"),
            {v["part"]: v["variant_of"] for v in g.get("spare_variants", [])})]
    # unattached parts appear only in a diagnostic preview, at the pose their saved frame gave them; spare variants
    # are left out of the assembly, so only a diagnostic preview shows them too
    missing = [o for o in g["unattached"] if o not in poses]
    spares = [v["part"] for v in g.get("spare_variants", []) if v["part"] not in poses]
    return report, {"poses": poses, "missing": missing, "spares": spares,
                    "fallback": {o: g["fallback_world"][o] for o in missing + spares}}


def _needs_loose_path(project) -> bool:
    """The contact solver below needs one model volume per object and recoverable source frames; otherwise
    (multi-part objects, or no source offsets at all) use the loose-parts rigid placement."""
    model = [v for v in project.volumes if v.is_model]
    per_object = {}
    for v in model:
        per_object[v.object_id] = per_object.get(v.object_id, 0) + 1
    if any(n > 1 for n in per_object.values()):
        return True
    offsets = [v.source_offset for v in model]
    return all(o is None or not np.any(np.abs(o) > 1e-9) for o in offsets)


def _setting(v, key: str, project_settings: dict):
    """A volume's effective setting: its part override, else its object's, else the project's."""
    for scope in (v.part_settings, v.object_settings):
        if key in scope:
            return scope[key]
    return project_settings.get(key)


def analyse_project_layers(path: str, out_file: Optional[str] = None, plates=None, pixel: float = 0.2, log=print) -> dict:
    from ..slicing.layers import SliceSettings, analyse_volume, verdict
    project = BambuProject(path)
    st = project.settings

    def num(key, default):
        try:
            return float(str(st.get(key, default)).rstrip("%"))
        except ValueError:
            return default

    from .grouped import print_tolerances
    s = SliceSettings(layer_height=num("layer_height", 0.2), first_layer_height=num("initial_layer_print_height", 0.2),
                      threshold_angle_deg=num("support_threshold_angle", 30.0), pixel=pixel,
                      line_width=print_tolerances(st)["line_width_mm"])   # the project's own extrusion width
    rows = []
    for v in project.printed_volumes():
        if plates and v.plate not in plates:
            continue
        r = analyse_volume(v.world_mesh(), s, v.name)
        r.update(plate=v.plate, object_id=v.object_id, verdict=verdict(r),
                 support_enabled=str(_setting(v, "enable_support", st)),
                 support_type=_setting(v, "support_type", st))
        rows.append(r)
        log(f"plate {v.plate} {v.name:18} first {r['first_layer_area_mm2']:8.1f} mm2  {r['verdict']}")
    result = {"source": project.record, "settings": s.__dict__, "volumes": rows,
              "evidence_label": "geometric layer analysis (not a slicer; supports/G-code not generated)"}
    if out_file:
        emit_json(result, out_file)
    return result
