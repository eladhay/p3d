"""A self-contained HTML view of an assembly graph, for troubleshooting: the assembled parts rendered in their
filament colours with every chosen attachment drawn on top, the parts the graph could not attach in a tray, and
a table of every candidate with its evidence.

Written by ``p3d assemble --graph``; open it in any browser (no network needed beyond the optional web fonts)."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np

STRONG, MEDIUM = 0.8, 0.3          # edge score bands shown as strong / medium / weak


def _band(score: float) -> str:
    return "strong" if score >= STRONG else "medium" if score >= MEDIUM else "weak"


RENDER_CHUNK = 100_000     # faces rasterised at a time: memory follows the image and a chunk, never the face count
RENDER_SAMPLES = 1_000_000  # samples placed at a time: large triangles take many each, so batches count samples


def _grid(k: int) -> np.ndarray:
    """Barycentric weights of a triangle sampled k steps along each edge: (points, 3)."""
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    keep = i + j <= k
    a, b = i[keep] / k, j[keep] / k
    return np.stack([1 - a - b, a, b], 1)


def _rgb(c) -> np.ndarray:
    """A filament colour ("#rrggbb[aa]") as RGB in 0..1; grey when missing, lifted when near black."""
    try:
        base = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0 if isinstance(c, str) and c.startswith("#") \
            else np.array([0x9a, 0xa0, 0xa6]) / 255.0
    except ValueError:
        base = np.array([0x9a, 0xa0, 0xa6]) / 255.0
    return np.array([0.17, 0.17, 0.19]) if base.max() < 0.15 else base


def _splat(sel: np.ndarray, g: np.ndarray, xy: np.ndarray, tri: np.ndarray, shade: np.ndarray, depth: np.ndarray,
           rgb: np.ndarray, w: int, h: int) -> None:
    """Triangles ``sel`` sampled at the barycentric weights ``g`` into the z-buffer (``depth``, ``rgb``): the
    nearest sample of each pixel wins it."""
    p = np.einsum("pk,tkd->tpd", g, xy[sel]).reshape(-1, 2)
    d = (g @ tri[sel][..., 1].T).T.reshape(-1)
    owner = np.repeat(sel, len(g))
    px, py = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    idx, d, owner = py[ok] * w + px[ok], d[ok], owner[ok]
    o = np.lexsort((d, idx))
    idx, d, owner = idx[o], d[o], owner[o]
    first = np.r_[True, idx[1:] != idx[:-1]]                   # the nearest sample of each pixel
    idx, d, owner = idx[first], d[first], owner[first]
    nearer = d < depth[idx]
    depth[idx[nearer]] = d[nearer]
    rgb[idx[nearer]] = shade[owner[nearer]]


def _render(meshes: list, colours: list, lo, hi, scale: float) -> tuple[str, int, int]:
    """Front view (camera at -Y, x right, z up), flat shaded, transparent background; returns a PNG data URI.
    A z-buffer at the image's own resolution: each front-facing triangle is sampled no more than a pixel apart and
    the nearest sample wins its pixel, so a part of millions of faces costs its chunks, not a polygon each."""
    from PIL import Image
    w, h = max(8, int((hi[0] - lo[0]) * scale)), max(8, int((hi[1] - lo[1]) * scale))
    depth = np.full(w * h, np.inf)
    rgb = np.zeros((w * h, 3))
    for m, c in zip(meshes, colours):
        base = _rgb(c)
        for s in range(0, len(m.faces), RENDER_CHUNK):
            tri = m.vertices[m.faces[s:s + RENDER_CHUNK]]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            keep = n[:, 1] < 0
            tri, n = tri[keep], n[keep]
            if not len(tri):
                continue
            shade = np.clip(base[None] * (np.clip(-n[:, 1], 0, 1) * 0.65 + 0.35)[:, None], 0, 1)
            xy = np.stack([(tri[..., 0] - lo[0]) * scale, (hi[1] - tri[..., 2]) * scale], -1)     # (t, 3, 2) pixels
            edge = np.linalg.norm(xy - xy[:, [1, 2, 0]], axis=2).max(1)
            steps = np.clip(np.ceil(edge).astype(int) + 1, 1, 2 * max(w, h))
            for k in np.unique(steps):
                g, group = _grid(int(k)), np.flatnonzero(steps == k)     # each size's grid is dropped after it
                for b in range(0, len(group), max(1, RENDER_SAMPLES // len(g))):
                    _splat(group[b:b + max(1, RENDER_SAMPLES // len(g))], g, xy, tri, shade, depth, rgb, w, h)
    rgba = np.zeros((h * w, 4), np.uint8)
    rgba[:, :3] = np.round(rgb * 255).astype(np.uint8)
    rgba[:, 3] = np.where(np.isfinite(depth), 255, 0)
    buf = io.BytesIO()
    Image.fromarray(rgba.reshape(h, w, 4), "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), w, h


def write_graph_html(path: str, title: str, names: dict, colours: dict, meshes: dict, root: list,
                     placed: dict, tree: list, unattached: list, candidates: list, why_free: dict,
                     rejected: dict | None = None, spares: dict | None = None) -> str:
    """``meshes``: node meshes (node frame); ``placed``: node id -> 4x4 world pose of its node mesh; ``tree``: the
    chosen edges; ``candidates``: every candidate (dicts with child, parent, source, tier, score, evidence);
    ``spares``: parts left out as spare variants (part -> the placed part it is a variant of), shown in the tray
    beside the parts not attached."""
    spares = spares or {}
    world = {o: meshes[o].copy().apply_transform(M) for o, M in placed.items()}
    allv = np.vstack([m.vertices for m in world.values()])
    lo = np.array([allv[:, 0].min(), allv[:, 2].min()]) - 4
    hi = np.array([allv[:, 0].max(), allv[:, 2].max()]) + 4
    scale = 560.0 / max(hi[1] - lo[1], hi[0] - lo[0])
    img, FW, FH = _render(list(world.values()), [colours.get(o) for o in world], lo, hi, scale)
    centre = {o: m.vertices.mean(0) for o, m in world.items()}

    def px(p):
        return float((p[0] - lo[0]) * scale), float((hi[1] - p[2]) * scale)
    tray = list(unattached) + [o for o in spares if o not in unattached]
    CW, CH, PAD = 200, 84, 28
    FX = PAD + (CW + 40 if tray else 0)
    VW, VH = FX + FW + PAD, max(FH, len(tray) * (CH + 12)) + 2 * PAD
    e = html.escape
    svg = [f'<svg viewBox="0 0 {VW:.0f} {VH:.0f}" class="graph" role="img" aria-label="{e(title)} assembly graph">',
           f'<rect x="{FX - 12}" y="{PAD - 12}" width="{FW + 24}" height="{FH + 24}" rx="10" class="stage"/>',
           f'<image href="{img}" x="{FX}" y="{PAD}" width="{FW}" height="{FH}"/>']
    for ed in tree:
        a, b = px(centre[ed["child"]]), px(centre[ed["parent"]])
        svg.append(f'<line x1="{FX + a[0]:.1f}" y1="{PAD + a[1]:.1f}" x2="{FX + b[0]:.1f}" y2="{PAD + b[1]:.1f}" '
                   f'class="cand {_band(ed["score"])} tier{ed["tier"]}"><title>{e(names[ed["child"]])} → '
                   f'{e(names[ed["parent"]])}: {e(ed["source"])} (tier {ed["tier"]}), score {ed["score"]}</title></line>')
    for o, p in centre.items():
        x, y = px(p)
        cls = "node root" if o in root else "node free"
        svg.append(f'<circle cx="{FX + x:.1f}" cy="{PAD + y:.1f}" r="{4 if o in root else 6}" class="{cls}">'
                   f'<title>{e(names[o])} (object {o}) · {"root" if o in root else "attached by the graph"}</title></circle>')
    for k, o in enumerate(tray):
        x, y = PAD, PAD + k * (CH + 12)
        m = meshes[o]
        l2 = np.array([m.bounds[0][0], m.bounds[0][2]]) - 1
        h2 = np.array([m.bounds[1][0], m.bounds[1][2]]) + 1
        s = min(60 / max(h2[0] - l2[0], 1e-3), 64 / max(h2[1] - l2[1], 1e-3))
        thumb, tw, th = _render([m], [colours.get(o)], l2, h2, s)
        svg.append(f'<g><rect x="{x}" y="{y}" width="{CW}" height="{CH}" rx="8" class="card"/>'
                   f'<image href="{thumb}" x="{x + 8 + (64 - tw) / 2}" y="{y + 10 + (64 - th) / 2}" width="{tw}" height="{th}"/>'
                   f'<text x="{x + 80}" y="{y + 26}" class="cname">{e(names[o])}</text>'
                   f'<text x="{x + 80}" y="{y + 44}" class="cwhy">{e(why_free.get(o) or "")}</text>'
                   f'<text x="{x + 80}" y="{y + 64}" class="cstat weak">'
                   f'{e(f"spare variant of {spares[o]}") if o in spares else "not attached"}</text></g>')
    svg.append("</svg>")
    rows = []
    chosen = {(t["child"], t["parent"], t["source"], t["score"]) for t in tree}
    for c in sorted(candidates, key=lambda c: (names[c["child"]], -c["score"])):
        ev = c["evidence"]
        mark = "chosen" if (c["child"], c["parent"], c["source"], c["score"]) in chosen else ""
        rows.append(f'<tr class="{mark}"><td>{e(names[c["child"]])}</td><td>{e(names[c["parent"]])}</td>'
                    f'<td>{c["tier"]} · {e(c["source"])}{" · " + e(ev.get("kind", "")) if ev.get("kind") else ""}</td>'
                    f'<td class="num">{ev.get("fill_child_pocket", "")} / {ev.get("fill_parent_pocket", "")}</td>'
                    f'<td class="num">{ev.get("contact_mm2", "")}</td><td class="num">{ev.get("penetrating", "")}</td>'
                    f'<td class="num">{round(c["score"], 3)}</td><td>{"✓ chosen" if mark else ""}</td></tr>')
    rej = []
    for unit, attempts in (rejected or {}).items():
        members = ", ".join(e(names[int(o)]) for o in unit.split(","))
        seen = set()
        for a in attempts:
            key = (a["member"], a["parent"], tuple(a["sites"] or ()), a["why"])
            if key in seen:
                continue
            seen.add(key)
            rej.append(f'<tr><td>{members}</td><td>{e(names[a["member"]])} → {e(names[a["parent"]])}</td>'
                       f'<td class="num">{e(" / ".join(x for x in a["sites"] or [] if x))}</td><td class="num">{a["score"]}</td>'
                       f'<td>{e(a["why"])}</td></tr>')
    rej_html = ("" if not rej else '<section><h2>Why these parts were not attached</h2><div class="tablebox"><table>'
                '<thead><tr><th>Unit</th><th>Tried</th><th>Connectors</th><th>Score</th><th>Rejected because</th></tr>'
                '</thead><tbody>' + "\n".join(rej) + '</tbody></table></div></section>')
    page = _TEMPLATE.replace("%%REJECTED%%", rej_html).replace("%%TITLE%%", e(title)).replace("%%SVG%%", "\n".join(svg)).replace("%%ROWS%%", "\n".join(rows))
    page = page.replace("%%SUMMARY%%", e(f"{len(root)} root parts from the saved frame, {len(placed) - len(root)} attached "
                                         f"by the graph, {len(unattached)} not attached"
                                         + (f", {len(spares)} left out as spare variants." if spares else ".")))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(page)
    return str(path)


_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%% Assembly Graph</title>
<style>
:root { --bg:#f3f4f2; --panel:#fff; --stage:#e3e6e2; --fg:#1b1d1f; --muted:#5c6268; --line:#c9cdc8; --accent:#e8b400;
  --strong:#2f8a57; --medium:#c77700; --weak:#c8424f; --node:#1b1d1f;
  --body:"Source Sans 3","Segoe UI","Helvetica Neue",Arial,sans-serif; --mono:ui-monospace,"SFMono-Regular",Menlo,Consolas,monospace; }
@media (prefers-color-scheme: dark) { :root { --bg:#141615; --panel:#1d201f; --stage:#4a4f4c; --fg:#e8eae7; --muted:#a2a8a4;
  --line:#3a3e3c; --strong:#4cbc7c; --medium:#f0a23a; --weak:#f0707b; --node:#f4f5f2; color-scheme: dark; } }
body { margin:0; background:var(--bg); color:var(--fg); font:400 15px/1.5 var(--body); }
.wrap { max-width:1100px; margin:0 auto; padding-inline:20px; padding-block:24px 48px; display:grid; gap:22px; }
header { border-top:4px solid var(--accent); padding-top:12px; }
h1 { font-size:30px; margin:0; } h2 { font-size:20px; margin:0 0 8px; } .muted { color:var(--muted); margin:4px 0 0; }
.figure { background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow-x:auto; }
.graph { display:block; width:100%; min-width:640px; height:auto; }
.stage { fill:var(--stage); } .card { fill:var(--panel); stroke:var(--weak); }
.node.root { fill:var(--panel); stroke:var(--node); stroke-width:1.5; } .node.free { fill:var(--node); stroke:var(--panel); stroke-width:2; }
.cand { stroke-width:3; } .cand.strong { stroke:var(--strong); } .cand.medium { stroke:var(--medium); stroke-dasharray:7 4; }
.cand.weak { stroke:var(--weak); stroke-dasharray:2 4; }
.cname { fill:var(--fg); font:600 14px var(--body); } .cwhy { fill:var(--muted); font:11px var(--mono); }
.cstat { font:600 11px var(--mono); text-transform:uppercase; } .cstat.weak { fill:var(--weak); }
.tablebox { overflow-x:auto; border:1px solid var(--line); border-radius:10px; background:var(--panel); }
table { border-collapse:collapse; width:100%; min-width:760px; font-size:13px; }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); }
th { font:600 11px var(--mono); text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
td.num { font-family:var(--mono); font-variant-numeric:tabular-nums; } tr.chosen td { font-weight:600; }
.legend { display:flex; flex-wrap:wrap; gap:8px 20px; color:var(--muted); font-size:13px; }
.legend i { display:inline-block; width:28px; border-top:3px solid; vertical-align:middle; margin-right:6px; }
</style></head><body><div class="wrap">
<header><h1>%%TITLE%% Assembly Graph</h1><p class="muted">%%SUMMARY%% Hover a line or a dot for its details.</p></header>
<div class="figure">%%SVG%%</div>
<div class="legend"><span><i style="border-color:var(--strong)"></i>strong edge</span><span><i style="border-color:var(--medium);border-top-style:dashed"></i>medium</span>
<span><i style="border-color:var(--weak);border-top-style:dotted"></i>weak</span><span>○ root part (saved frame) · ● attached by the graph</span></div>
%%REJECTED%%
<section><h2>Every candidate</h2><div class="tablebox"><table><thead><tr><th>Part</th><th>Attaches to</th><th>Tier · source</th>
<th>Pocket fill (part / parent)</th><th>Contact mm²</th><th>Penetrating</th><th>Score</th><th></th></tr></thead><tbody>
%%ROWS%%
</tbody></table></div></section></div></body></html>
"""
