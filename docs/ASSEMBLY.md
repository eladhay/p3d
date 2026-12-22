# `p3d assemble` — how a Bambu project becomes an assembled model

`p3d assemble project.3mf --out work/assemble` reads a Bambu Studio project whose parts are laid out for
printing, works out where every part goes in the finished model, validates the result and writes an assembled
preview 3MF. Nothing in it is specific to one model: every decision comes from the project's own geometry,
metadata and print settings.

```
p3d assemble project.3mf --out work/assemble                         # default
p3d assemble project.3mf --out work/assemble --effort thorough       # bigger search budget
p3d assemble project.3mf --out work/diagnostic --diagnostic-preview  # also export a rejected candidate
p3d assemble project.3mf --out work/assemble --no-preview            # report only
p3d assemble project.3mf --out work/assemble --graph-out work/graph # also write the assembly graph
p3d assemble project.3mf --out work/tuned --params tuned.json        # other tuned thresholds
```

## Contents

- [Outputs and verdicts](#outputs-and-verdicts)
- [Choosing a strategy](#choosing-a-strategy)
- [Strategy 1: saved assembly view](#strategy-1-saved-assembly-view)
- [Strategy 2: loose parts](#strategy-2-loose-parts)
- [Strategy 3: authoring-frame recovery](#strategy-3-authoring-frame-recovery)
- [How contacts are judged](#how-contacts-are-judged)
- [Whole-model checks](#whole-model-checks)
- [Diagnostic previews](#diagnostic-previews)
- [Assembly-graph stage](#assembly-graph-stage)
- [Tuned thresholds (`--params`)](#tuned-thresholds---params)
- [Progress and memory](#progress-and-memory)
- [Layer analysis (`p3d layers`)](#layer-analysis-p3d-layers)
- [Worked example](#worked-example)

## Outputs and verdicts

Everything is written to `--out`:

| file | what it is |
|---|---|
| `assembly-report.json` | the full record: method, groups and poses, validation, judgment items, failures, timings (`stages`); while the run is in progress, a checkpoint (see [Progress and memory](#progress-and-memory)) |
| `<project>-assembled-preview.3mf` | the assembled model, for viewing (not a print file) |
| `<project>-diagnostic-preview.3mf` | only with `--diagnostic-preview` on a rejected run; see below |

The command prints a one-line summary and exits `0` when the assembly is accepted, `2` otherwise.

| `status` | meaning | accepted |
|---|---|---|
| `solved` | every part placed, connected, no collisions | yes |
| `needs_judgment` | placed, but something needs a person to look: an ambiguous placement, modelled interference, a part standing proud of its pocket, a disconnected result, or a result that does not stand or leaves most flat faces bare | no |
| `failed` | a placement error: a part inside another, or an overlap deeper than the line width | no |
| `unsolved` | no saved arrangement, no loose-part solution and no recorded source offsets: nothing to recover from | no |
| `incomplete` | a checkpoint: the run stopped (killed, out of memory, or an error) in `stage`; not a verdict | no |

Every search reports its per-stage timings, and the log lines carry elapsed time and peak memory (see
[Progress and memory](#progress-and-memory)).

Every preview is placed at the centre of the project's own `printable_area` (unless a prime tower is in the way, below) (an A1 mini project is centred at
90/90, a 256 mm bed at 128/128); on a multi-nozzle printer, at the centre of the area every nozzle reaches
(`extruder_printable_area`). Its report gives the full bed (`centre`, `size_mm`, `height_mm`), where the preview was placed
(`preview_centre`) and whether the assembled extents fit the reachable area and `printable_height`
(`preview.bed`); when the project records no bed these are null and the preview is centred at 128/128. The preview plate keeps the source's first-plate metadata (filament maps,
`filament_volume_maps` and whatever else that Studio version stores there), minus the plate images the preview
drops.

When Bambu Studio will print a prime tower on the preview plate, the preview is kept clear of it: the slicer
fails with a "gcode path conflict between WipeTower and model" when the tower overlaps the model. Whether there is
a tower follows Studio's `Print::has_wipe_tower` (prime tower enabled, and a multi-filament project, a smooth
timelapse or wrapping detection). Its footprint follows Studio's pre-slice estimate (`Print::wipe_tower_data`):
- the depth comes from the prime volume of the filaments the slice uses (the parts', every project filament
  when faces are painted, the process's wall and infill filaments, plate 1's tool changes (every project filament when that list is over 4 MB and not read), and the support filaments
  (a slot past the project's filaments prints with the first) when supports are on, forced under the first layers or
  under a raft), at least the height-dependent floor
  (`min_depth_per_height`);
- rib-wall towers are square, with their ribs added;
- the brim is automatic by height when `prime_tower_brim_width` is -1, and two line widths of padding are added;
- the rectangle is turned by `wipe_tower_rotation_angle` about the plate-1 anchor (`wipe_tower_x`/`wipe_tower_y`)
  and boxed;
- an option the project does not record takes Studio's default (rib wall on, 150 % infill gap, 8 mm ribs,
  3 mm brim, 45 mm³ prime volume), and an option saved under its old name (the tower, prime volume, timelapse and support options that Studio's
  `handle_legacy` renames) is read as Studio reads it.

The preview then goes to the position nearest the centre that clears the tower where the project saved it, with
the model's brim (and its raft's expansion), 2 mm of air, and both brims on the bed (inside its outline when `printable_area` is not a rectangle; an outline
of more than 1024 corners is not read, and no placement is claimed) and off excluded regions (each four points of
`bed_exclude_area` one rectangle, and more than 32 regions searched as the one box around them; the model also keeps out of the box around `wrapping_exclude_area` when wrapping detection
is on, and so does the tower). The search tries a 2 mm lattice (coarser on a very large bed, so it stays bounded) plus the positions just beside each obstacle, all on the micrometre grid the positions are written to. Only when no position does, or
the saved tower's footprint leaves the bed, is plate 1's anchor moved, as little as possible, in
`project_settings.config`; every other setting stays as it was. `preview.prime_tower` reports the anchor, the
estimate (`estimated_size_mm`, `footprint_offsets_mm`, `brim_mm`), `moved` and `clear` (false when nothing fits;
null when the caller fixed the centre; for a compacted tower (no sparse layers in a by-layer print, plate 1's own sequence winning over the project's, without a smooth timelapse or wrapping detection), whose
toolhead and rod keep-outs are not estimated here; and with supports on, since only the model's own footprint is kept clear; `note` says which). The estimate is recomputed here, not run by the slicer; the slice decides.

A preview that crosses the plate's edge or `printable_height` still opens in the Studio app, where the parts
outside the print volume are coloured as such. Studio's command-line image export (`--export-png` and the plate
thumbnails it draws) is stricter: it tests each volume on its own and draws only printable volumes that lie
wholly inside the plate's bounding box, height included (`is_volume_in_plate_boundingbox` in Studio's
`GLCanvas3D.cpp`). Parts that cross it are left out, so such a preview exports as a partial image, or an empty
one when no part lies wholly inside. The preview stays at true scale, in its assembled orientation, on the
project's own printer, so it renders whole there only when every part lies inside the plate and its height.
(`preview.bed.fits` is stricter still: it also fails for a preview that only overlaps an excluded region or
leaves the area every nozzle reaches, and such a preview can still export whole.) Marking the build item
non-printable does not help: non-printable volumes are never drawn in that export.

### Options

| option | effect |
|---|---|
| `--effort fast\|normal\|thorough` | placement search budget per group for the saved-view and loose-parts strategies (authoring-frame recovery and the assembly-graph stage ignore it). The cost is estimated up front and logged; there are no timeouts. Default `normal` |
| `--no-preview` | write the report only |
| `--diagnostic-preview` | also export an unaccepted candidate for inspection. Never changes acceptance. Conflicts with `--no-preview` |
| `--graph-out DIR` | write `graph.json` and `graph.html` for troubleshooting when the [assembly-graph stage](#assembly-graph-stage) runs; otherwise `graph.json` says why it did not |
| `--params FILE` | run with other [tuned thresholds](#tuned-thresholds---params) (a JSON file; default `$P3D_GRAPH_PARAMS`, else the built-in values) |

## Choosing a strategy

`p3d assemble` is one engine, run in stages; each stage works only on what the stages before it left open.

**Kit plates.** Before any stage reads the project, an object whose one mesh holds several parts laid out apart
on the bed (a kit's `Plate 1 - Black.STL`: a car body, two wheels and two axles in one file) is split into its
parts (`plates.py`). Its pieces (shells, none open: a piece with an edge only one triangle uses is a sheet, which
may be one surface of a model, so such a mesh is never split; a few edges three triangles share do not count; a scrap too small to be a piece,
a stray triangle, goes with the part whose box is nearest)
fall into clusters whose boxes, in the printed pose, stay more
than `saved.plate_gap_mm` (0.5 mm) apart, and every cluster rests on the bed (its lowest point within
`saved.plate_bed_mm`, 0.2 mm, of the object's). Pieces whose boxes meet stay one part: a print-in-place chain's
links interlock, a hub sits in its tyre, an eye is held up on a face. Each part becomes an object of its own,
named after its plate with its number (`Plate 1 - Black.STL #2`, front to back, then left to right), with no
saved place (a plate's layout is the printer's, not the model's), and the preview writes its mesh as an object
of its own, a chunk at a time, each triangle keeping its painting (`paint_color` and the like; property references
to the plate's material resources are not carried). Only an object of one model volume is split.

It then picks one of three placement strategies from what the project contains:

```mermaid
flowchart LR
    p["Bambu project"] --> q1{"Usable saved<br/>assembly view?"}
    q1 -->|yes| s1["1: saved assembly view"]
    q1 -->|no| q2{"Multi-part objects or<br/>no source offsets?"}
    q2 -->|yes| s2["2: loose parts"]
    q2 -->|no| s3["3: authoring-frame recovery"]
    s1 & s2 & s3 --> q3{"Accepted?"}
    q3 -->|no| g["assembly-graph stage"]
```

| the project has… | stage | code |
|---|---|---|
| a usable saved assembly view | decode it into rigid groups, keep what already fits, search for the rest | `assembly/saved.py`, `grouped.py`, `rigid.py` |
| no usable saved arrangement, and multi-part objects or no recorded source offsets | anchor the largest object, seat the rest into recesses or place them by search | `assembly/grouped.py`, `recess.py`, `rigid.py` |
| no usable saved arrangement, one volume per object, recorded `source_offset` | recover each part's authoring frame and solve outliers by ICP | `assembly/solver.py` |
| a placement that is not accepted | re-attach the parts as a tree of evidence-backed edges from the trusted core of the saved frame, or from the largest part when no saved frame relates two parts | `assembly/graph.py`, `graph_view.py` |

If the chosen path finds nothing to work from, the status is `unsolved`.

When placement is not accepted (`needs_judgment`, `failed`, or `unsolved` for a recovery with nothing to work
from), the [assembly-graph stage](#assembly-graph-stage) re-attaches the parts: from the trusted core of the saved
frame, or, when no saved frame relates two parts (loose parts, a plate layout, a default row), from the largest
part. Its tree replaces the placement when it ranks higher (`solved` over `needs_judgment` over `failed`; a tree
whose only judgment item is its untrusted joints ranks as `solved` for this choice, though its verdict stays
`needs_judgment`), or ranks the same when the graph found the saved view to be a layout (`root_report.layout`); the report then keeps the placement's verdict under `placement` (with the placement's `method`), and
otherwise the graph's under `graph_stage`. A solved placement never runs it, and neither does a loose placement
that split an object into separate prints (the graph's nodes are whole objects, so those pieces would go
unchecked); `graph_stage` then says why. Cut connector
pairs that placement found no rigid move to meet stay judgment items whichever result is kept, since the graph does
not check them. The placement's audit of imports joined into one saved frame (overlaps, coincident volumes, imports
that no longer touch) is of its own poses; the graph audits the joined imports it keeps in its root against each
other on its poses instead (`joined_collisions`): an overlap between them, coincident volumes included, is where
the designer's colours interpenetrate, so it is a judgment item to check when assembling, not a collision, and
imports that no longer touch show as separate pieces.

## Strategy 1: saved assembly view

When the project carries Studio's saved assembly view, `p3d assemble`:

1. **Decodes it into rigid groups.** Objects sharing an arrangement origin form a group. Offsets are read in raw
   or source units, whichever the contact evidence supports. Cut siblings are kept in their shared frame.
   - **Pieces of one import share its frame.** Studio names the objects it splits an import into after the
     file (`Fixture AMS.stl_12_A` is piece 12 of `Fixture AMS.stl`; a bare `Bracket_2` is not taken for a piece), and
     each piece's offset is its place in the import's
     frame. Moving a piece in the assembly view (a fly set aside, a lily pad moved off its mug) changes its
     arrangement origin but not its offset, so pieces of one import with a nonzero offset and the same rotation
     are one group however they key (`decode.import_joined`). A piece a cut or Boolean edit re-centred lands
     buried in the others and leaves the group again, as any buried member does. A file whose piece names occur
     twice (the split model imported or duplicated more than once) is left as it keys: it has no one frame.
   - **Imports of one scene share a frame.** Parts exported separately from one scene (each colour of a figure
     on its own) are separate imports with their own origins, so each becomes its own group. A group joins
     another when, placed by their offsets alone, together they form at least two fewer separate pieces than
     apart, and no member has more than 40 % of its surface, or of its volume, deep inside the other group's parts
     (parts misread into one frame pass through each other; designed overlaps between colours are partial; solids
     that coincide meet at every surface sample but share their whole volume). Studio centres an
     import on its bounding box, so two imports centred that way share an origin only where their boxes span a
     similar stretch of the scene (half or more on each centred axis): the wisps of a base, centred on the same
     point as the figure, are left to the search. An import centred on every axis joins only another centred on
     every axis too (each colour of one figure): one whose box is off its origin is a file's pieces laid out
     apart (a print layout), and its piece meeting the first import's centre is a coincidence of two origins
     (an object with no offset is centred wherever it lies, so this does not apply to it).
     Each import is checked on its own, and a join whose overlap
     cannot be measured (an open mesh) is refused. So is a join where one import's negative volume reaches into
     another import's material (the other's surface inside the cutter, or the cutter's own surface inside the
     other's material, as for a cutter wholly enclosed in it): a joined frame is one body, whose cutters would cut
     every import in it. Frames that do not join the largest one are tried against each
     other the same way. A single object with no saved offset (usually one never placed) is a candidate too, at
     its own origin: it never seeds a cluster, joins only on the same knit, overlap and span evidence, and is
     otherwise left unanchored. Where its centre is also one of the frame's imports' centres (within 1 mm) and it
     reaches more than 5 % inside the frame, it was parked on that import's spot (a body's stripe on the spot of
     its legs) and is left unanchored too, whichever of the two joined first; flush there, it can still join. A single object with a nonzero offset and a non-unit scale is posed by its raw
     offset unless the scaled reading (offset in source units) knits the scene clearly better: at least two
     pieces, measurably at most 40 % inside (surface and volume, both ways, as the join measures them), and more knit (or, at equal knit, less overlap) than raw; that
     reading is kept only if it joins (`decode.single_pose`). The report lists each cluster and its joins under
     `decode.shared_frame`. A joined frame
     is one rigid body during placement, so its imports are audited against each other at the final pose
     (`validation.joined_frames`): an overlap beyond a line width where the offsets put them is a judgment item
     (status `needs_judgment`), never accepted silently, unless only a spot reaches it: no deeper than three line
     widths and beyond a line width on under 0.1 % of the sampled surface, marked `spot` in the report. So is a pair whose surfaces only meet but whose volumes
     coincide (more than 5 % of one's material deeper than a line width inside the other:
     `shared_volume_fraction`), and a frame whose imports no longer touch at the final pose (a cut-connector
     registration moved one off its partners: `components`).
   - **Joined imports are registered.** Because Studio centres each import on its own box, the offsets that join
     imports can leave one a few to tens of mm off its partners. Each joined import is therefore registered
     against the rest of its frame by translation only (imports of one scene share orientation). The fit at its
     offsets is measured first: an import whose surface already lies snugly against the rest over at least a
     tenth of the smaller side's surface, with almost none of it inside, is in place and is never moved (measured
     within 1 mm on each part's own field, which the join checks already built, then within 0.4 mm on a finer
     field of the whole rest).
     Otherwise shifts up to 40 mm are searched (4 mm steps, then 1 mm), scored by snug surface less ten times the
     surface inside. A shift is taken only when it is at least 1 mm, at least doubles the snug surface, leaves at
     most 0.5 % of the surface inside, and is a sharp peak: moving it 2 mm along any axis, either way, loses at
     least a tenth of that fit. Each round the import that gains the most snug area moves first (the smaller one
     on a near tie, so a body does not move to meet a stray piece), and the rest are measured again. The moves
     are reported under `decode.import_registration` (offset, snug and inside shares before and after, and the
     fit 2 mm off).
   - **Imports that did not join can still join by fit.** An import's offset can be so far off that it never knits
     with the others. Once a joined frame shows the scene's imports share
     orientation, every other saved frame of two or more parts is searched against the largest frame the same
     way, but up to 60 mm each way: first on an 8 mm grid, where the strongest ten peaks (places no grid
     neighbour beats, so two sockets two steps apart are two places) are refined on the 4 mm grid, then each at
     1 mm on the fine field (0.4 mm band) and compared there, since a 2.2 mm band is wider than a small import's
     own features. The fine field is built only if some peak, read on the coarse field in twice the fine band,
     could pass the test below. It joins only
     where at least a quarter of its surface seats snugly (or 2000 mm² of it, for a large import that touches the
     rest only in places), every other place (more than 8 mm away, or than the 7 mm within which the 4 mm grid's
     peaks are one) scores at most 0.8 of that one, and the fine checks above hold (sharp, at most 0.5 % inside).
     Its surface is the one it keeps: outside its own cutters and, for an object of several overlapping volumes,
     on their union (a face buried in another of its volumes does not count, one flush with another's counts
     once). Each member is sampled in proportion to that surface, so the snug share and the 2000 mm² are of the
     same surface. Otherwise it is left to the search. What was tried is reported under `decode.import_registration_free`, and a frame that joins is listed
     as one of the frame's imports (each of its own imports, when it was itself joined from several), so the
     joined-frame audit checks it like the rest.
   - **So can objects with no offset.** An object with no saved offset in such a scene is an import of its own. Turned like the members of the largest frame
     joined from several imports (rotation only: a scaled object keeps its scale), it is searched the same way
     (but on the 4 mm grid from the start, which a narrow place cannot fall between), centred on the frame's box
     and, axis by axis, over every shift that brings its box to the frame's, against the frame plus
     the objects already joined (so a seat taken once is not offered again), and joins on the same terms; it may
     stay where it is if that is the place that fits. Every such object is searched before any seat is taken: the
     one seating the most snug area joins first and the others are searched again with it in place, so object
     order does not decide a contested seat. A copy that would end up with more than half its volume inside the
     frame's material (a second identical part over the first; a socket cut by a negative volume is not material)
     stays apart; where a mesh is open, so that no volume can be measured, more than half its surface snug on
     the frame's does the same. Reported under
     `decode.import_registration_loose`.
   - **A source-offset scene is a rigid unit.** Studio records the translation it removed from each imported
     mesh (`source_offset`). When the parts were exported from one modelling scene (a figure's parts, each its
     own file), each mesh placed at its offset rebuilds the figure, even where the saved view is a default row. The offsets are a hypothesis, checked
     like a saved frame: both readings (mesh plus offset, and the volume matrix applied first) are posed, and
     the largest touching component becomes one rigid group (convention `source`) only when it holds at least
     three parts and 60 % of the objects with an offset (export batches laid out for printing fall apart into
     many pieces), no part lies buried in another, and no part has more than 20 % of its surface deep inside
     another (a part under 2 % of the other's surface area is exempt). Like a joined
     frame, the unit is one rigid body during placement, so its parts are audited against each other at the
     final pose (`validation.joined_frames`): an overlap beyond a line width is a judgment item. It is adopted
     only when it relates at least as many parts as the largest saved frame, and only parts that no saved frame
     of two or more holds join it. A part with no saved offset that a frame took in by geometry alone is a
     weaker tie: it neither holds a part nor counts towards the frame's size, and an adopted unit takes it from
     that frame. Where such a part
     was the only bridge between the frame's imports, the frame competes as the pieces it falls into without it.
     A frame a unit took a part from is rebuilt as it was joined: in the original order, each import stays only
     where it still knits what remains by two pieces; the rest form frames of their own. Both readings are
     always posed (unless the volume matrices make them one);
     the larger unit wins, and between units of one size the one whose parts run less into each other. What was
     tried is reported under `decode.source_unit`. A modelling scene
     may be Y-up: see [the whole-model checks](#whole-model-checks).
2. **Keeps a group where its saved position already seats it.**
3. **Places the rest** by a budgeted signed-distance search with symmetry priors.
4. **Refines** with an exact-distance pass that removes grid-sized error.
5. **Uses Bambu cut connectors as evidence.** Each `_A`/`_B` cutter pair must be coaxial, with its mouths
   meeting on the cut face. A piece whose pairs disagree is re-registered from them, moving as little volume as
   possible.
6. **Treats members parked inside other parts** (connectors left at the origin) as loose.
7. **Bridges gaps with rods.** A rod-like part with no saved position (in a loose project, any rod) that spans a
   gap end to end between two placed pieces of the assembly is placed there: one connected piece of its material
   (after its own cutters, on a grid fine enough that a slit thinner than its cells still cuts; volumes that
   touch, such as the two colours of one shaft, are one piece, judged on cells whose diagonal is no longer than 1 mm, or not at all)
   reaches from end to end, each placed piece lies beyond one of its ends along its axis, nothing touches its
   middle,
   and both ends meet their pieces within reach without interpenetration, checked both ways (no placed piece,
   however small, may lie inside the rod; a refinement that slides over one falls back to the valid position
   it started from). The stored orientation is kept when it bridges; otherwise every distinct orientation is
   ranked by pieces met, gap and exact objective. Fine refinement may not pull either end away from its piece.
   Negative volumes are cavities: a socket's walls count as contact, its removed faces do not, and a cutter only
   cuts the object it belongs to (an insert's own cavity keeps its walls inside the host's socket). Placed pieces closer than 1 mm are one piece; a thin feature of the smaller
   one is found on points covering its surface, not left to random samples.
8. **Seats loose connectors in matching cutter holes**, including a dowel's two holes across a cut. Orientation
   and spin are both searched.
9. **Judges every contact** against the project's own print settings (see
   [How contacts are judged](#how-contacts-are-judged)).

## Strategy 2: loose parts

Projects with no usable saved arrangement take the loose path:

| stored in the project | after `p3d assemble` |
|:---:|:---:|
| ![A disc with a hole and a peg lying on its side next to it](images/assemble-before.png) | ![The peg turned upright and seated in the hole](images/assemble-after.png) |


- **Anchor.** The largest object anchors the assembly. Parts of one object that do not touch become separate
  groups.
- **Clear recesses first.** Each part is first offered the *clear recesses* of what is already placed: pockets no
  other part occupies, with direct clearance along their insertion axis.
  - The insertion axis is the direction the pocket's content can be withdrawn straight out, snapped to the
    pocket's flat floor or walls.
  - Pockets are found at the part's size and at half of it, so a counterbore over a narrow hole yields the hole.
- **Seating.** A seated part is pushed in from outside with small wiggles, settled off the floor, and judged by
  what stops it:
  - the floor or a shoulder means **seated**;
  - the pocket's walls mean it **stands proud** (a judgment item).
- **Protrusion** beyond the opening (an eye's dome, a hat's brim) is reported as a fact, never a fault.
- **Orientation.** Candidates (the part's flat-face normals and principal axes pointed down the pocket) are
  compared with the stored orientation by exact pocket fill.

## Strategy 3: authoring-frame recovery

For a plate-layout project with one model volume per object and no saved arrangement or loose-part solution:

1. **Recover each part's authoring frame** from Bambu's recorded `source_offset`, testing both frame hypotheses
   against contact evidence.
2. **Build a contact graph** of the recovered parts.
3. **Solve outliers** (parts exported at the origin) by plane-anchored, translation-only ICP, ranked on deep
   interpenetration and contact.
4. **Audit penetration** with the same overlap rule as the other strategies: a part inside another by up to
   three line widths is modelled interference (a judgment item, status `needs_judgment`); deeper is a collision.
   `failures` and `rejected_because` name every reason (disconnected contact graph, unsolved parts, collisions),
   and audit rows identify parts as `name#object_id`, because file names repeat.

The result is accepted only when the contact graph is connected, every outlier is solved and the audit is clean;
otherwise the assembly-graph stage runs, rooted on the largest part (recorded source frames can be export batches
turned against each other, such as a figure's legs exported upside down under its base, so they root nothing).
A low registration residual can still leave a piece on the wrong side of a socket.
Compare a host with and without a negative volume in the [worked case study](ASSEMBLY_CASE_STUDY.md).
Measure penetration and connectivity independently. A part near an import's origin
can be a separately exported insert. One misplaced parent can also strand its dependents.

## How contacts are judged

Every contact is judged against the project's own layer height and line width:

- **Placement errors are failures**: a part inside another, or an overlap deeper than the line width.
- **Modelled interference is a judgment item**: an overlap that no small move of either group reduces is
  reported for a person to check when assembling, not rejected.

## Whole-model checks

Every acceptance test above is local (each joint's evidence, each pair's overlap, connectivity), so a result can
pass them all and still be nonsense. Every result with every part placed is checked as a whole (`whole_model` in
the report), before the engine decides whether to run the next stage or which stage's result to keep: a placement
these checks flag goes on to the assembly graph like any other unaccepted one.

- **Does it stand?** The convex hull of the result needs a face within 45 degrees of straight down with the
  centre of mass over it (`whole_model.stands`: tilt, how far inside the face the centre of mass falls, and the
  face's plane). Negative volumes are not material: they move the centre of mass (overlapping ones counted
  once), take their hull points away and add the faces they cut, under the pose of each piece they cut. A result
  built on recorded source offsets (a source-offset unit, authoring-frame recovery, or an assembly graph whose
  root parts sit at their recorded offsets) that does not stand Z-up but stands Y-up is turned Y-up: many modelling tools work Y-up. `up_axis` records the turn; poses, volume poses,
  the whole-model measurements and the preview are turned, and every other position in the report stays in the
  source scene's frame (`up_axis.turn` brings it upright). Any result that stands only tipped (its resting face
  more than 1 degree from straight down) is turned, in the same way, to the axis (±X, ±Y, -Z) on which it stands
  level, the one whose centre of mass falls furthest inside its base when several do: a sculpting tool's scene
  (ZBrush's -Y up) otherwise lies on its side in the preview. Otherwise a result
  that does not stand is a judgment item: right for a model meant to hang or sit on a pin, a sign of misplaced
  parts otherwise.
- **Are its flat faces covered?** A correct assembly covers its cut faces and seats. The share of flat-face
  area (faces of 40 mm² or more, the face it stands on excluded) with no other part within 1 mm is reported
  (`whole_model.flat_faces`); each separately placed piece of a split object counts as its own part, and
  surface a negative volume removed covers nothing. Above 70 %
  on a model with at least 20 flat faces it is a judgment item (a model of plain blocks is all flat faces).

## Diagnostic previews

Every result with all its parts placed that did not fail gets the regular, printable
`-assembled-preview.3mf`, whatever its verdict: a `needs_judgment` result a person accepts can be sliced as
written. `--diagnostic-preview` additionally exports an unaccepted candidate when the engine has computed poses
and the regular preview cannot show it: a failed result, parts with no placement (shown at their saved pose), or
spare variants left out of the assembly.

- These files end in `-diagnostic-preview.3mf` and the report labels them `diagnostic_unaccepted`. The report's
  `preview` is the diagnostic one when there is no regular preview; beside a regular preview it is
  `diagnostic_preview`.
- They keep the engine's rejection and exit code 2. They are inspection artifacts, not print files or accepted
  assemblies.
- Cases without recoverable poses have no preview (`preview_unavailable_reason` says why).
- Embedded mesh resources and external mesh members are preserved during export. A mesh kept in the main
  model member is referenced without `p:path` (Studio's importer stores main-member objects under an empty
  path, so a self-path imports as no geometry); meshes in other members keep theirs
  (`preview.component_references`).
- Their build item is written `printable="0"`, so Studio's command-line image export draws nothing for them
  (see [Outputs and verdicts](#outputs-and-verdicts)); open them in the Studio app instead.

## Assembly-graph stage

The stage that repairs an unaccepted placement (see [Choosing a strategy](#choosing-a-strategy)).
Placement trusts the saved frame's rigid groups; the graph trusts only what the evidence supports, and re-attaches
everything else one evidence-backed edge at a time. Its report (`method: "assembly graph"`) carries the `root`,
the chosen `tree` and any `unattached` parts.

- **Nodes and root.** Every part is a node. Each touching component of the saved frame loses its members sunk
  into the others (half or more of their material boundary, by area, inside the others' material), and what is
  left must still touch; the root is the largest of these cores (the one with more material, from the material
  grid so overlapping volumes count once, when two are equally large). A floating component whose every member
  is a piece of a split import with pieces in the root (`Statue.stl_3` beside `Statue.stl_1`) stays in the root
  (`root_report.import_kept`): its offset from them is the source file's own, as a statue's base set apart from
  the figure by a cloud that is another import. As when imports are joined, only a piece with a nonzero offset,
  turned as a root piece of its file is, counts: one a Boolean edit re-centred, or one turned by hand, is left
  to the graph. So is every floating piece of a file with as many pieces floating as in the root or more: such a
  file is a print layout, its pieces laid apart to be joined later (a tail's sections and their dowels); pieces
  re-centred or turned by hand count for neither side. A print layout's saved places give its pieces no saved
  candidates, no frame for a rod to span and no joined-import allowance for overlaps: each piece is searched as
  a part with no saved place (resting contact against the root, a unit of its own). A sunk piece of such an import that still shows (less than three quarters of its surface inside
  the others) is an inlay of one colour set into another's surface, and stays in the root too (`root_report.import_inlays`), when every root part it is set into
  deeper than the audit allows is another import of its joined frame: their overlap is then judged as joined
  imports' (below), where in an ordinary frame it would be a collision. Without a saved frame of two or more
  members, the largest part (by material) is the root, and every other part keeps its stored orientation and its
  as-printed scale and handedness (the saved view's, else the build transform's own stretch, as on the loose path)
  until its own evidence places it. Only a project without model parts has no root (`unsolved`). When two root
  members not joined as imports still lie in each other (more than 2% of either's surface deeper than 0.9 mm in
  the other), the engine treats the saved view as a layout. The largest part alone is the root (`root_report.layout`) and the saved
  places of every saved frame are not offered as attachments, nor are rods bridging its gaps; each part is placed
  by its own evidence. The graph's report keeps `root_report` when the placement is kept.
- **Features on demand.** A part's joint features are extracted the first time a search needs them, so a root
  part no free part is offered to costs nothing.
- **Names.** `turn_kept`, `face_rivals`, `rest_on_figure`, `layout_heights` and `weak_edges` below are functions in
  `p3d/assembly/graph.py`, not report keys.
- **Candidate edges** come from five kinds of evidence, cheapest and most certain first:
  - *saved*: the part's saved pose relative to its saved neighbours (not in a layout, above);
  - *joint*: an open pocket or socket of another part matched with the part's peg or pocket (pin holes down to
    1.5 mm closing radius) by axis alignment, spin and slide, then seated in six degrees of freedom on the
    other part's surface (rough axis estimates are corrected this way; a seat whose feature slides off its
    partner's axis or out of its reach, or turns more than 60 degrees from facing it, keeps its measured evidence
    but no longer claims either connector), scored on fill both ways, lined walls, contact and
    penetration. Per pair of parts, the 12 feature pairings closest in size are searched, plus the 4 of the rest
    that the saved layout brings closest together with their axes facing (repeated sockets of one size cannot
    push the real connector out), plus the 2 of the rest with the largest features (a post into a hammer's head is
    outnumbered by small recesses that match each other more closely). A tube's width is its outside, not its
    wall, when it is at least as long as that outside radius or at least 3 mm long (a shorter ring is a rim, read
    by its volume: `features.tube_length`, `features.tube_min_length`), and it is gated against a pocket's opening, or its
    volume-equivalent width when wider (a cut's dowel, its rim read as a tube, fits a socket read part full under
    the other half's lid by the socket's opening). A hole into a hollow (a hammer's hollow head) is also a pocket: read at a 9 mm closing radius, an opening
    of at most 8 mm radius with the hollow reaching 2.5 opening radii behind it is cut to the bore under the
    opening, 12 mm deep. Such a hole's wall is a thin rim, so a peg in it is lined by the share of the peg that has
    gone in through it, and a peg at least half in and at least 0.8 of the hole's radius is held like a pin in its hole: a large part is not asked for
    its usual share of contact (`joints.sheathed`). Such a joint's evidence carries `neck`: the hole's radius, the
    lining the surfaces alone gave (`surface_lined`), the share sheathed and whether it is `held_as_pin`. Two pieces of one long part (a handle cut in two) meet end to end on a
    small key that surface detail of its size outnumbers: up to 4 pairings of features at both parts' tips (a
    pocket's mouth or a peg's base within 4 mm of the far end along the part's long axis, the axis of its surface
    from each face's exact second moment, so no tessellation tilts it, facing within 40 degrees of it; a peg half the
    part's length is the part, not a key) are searched as well, and such a key lined at least 0.8 both ways, with
    the parts' long axes within 45 degrees, bears on its end faces: when at least 15 mm² of contact lies on the end
    face, within 2 mm of the plane the key leaves from and more than 0.5 mm beyond the key's widest reach (a square
    key's corners included, plus half a feature voxel's diagonal, so the faces meet, not just the key's walls), that much contact backs it fully
    (`joints.tip_*`, `joints.key_clear`, `joints.shoulder_mm`); such a joint's evidence carries `tip`: the end-face contact read
    (`end_face_mm2`) and the contact then asked for (`support_need_mm2`, none when the part's usual share applies). A handle held in a fist is a *grip*: a part's see-through holes 1.5 to
    8 mm in radius (`rings`: each piece of the part, its negative volumes cut away, looked through from 240
    directions; each hole placed where material wraps at least 0.4 of a circle round it, one per hole whatever the
    view, at most 6 per piece, and none on the axis of a peg of the same piece, since a tube post's bore is found as the
    tube) are paired with round stretches of a long piece (`shafts`: 6 mm windows every 2 mm along the long axis of
    what its cutters leave, at least 3 diameters long, whose
    surface lies within a quarter of their radius of it, runs of windows within 15% of their median radius joined
    into one stretch) 0.85 to 1.25 times as wide, sliding anywhere along the stretch and 3 mm past its end windows,
    at most 12 pairings per pair of parts (`RING_*`, `SHAFT_*`, `GRIP_*`). A grip is held like a pin while the shaft
    still passes through the ring: the ring's centre within its opening of the shaft's axis, the shaft reaching
    past both ends of its 8 mm channel, and the ring's own walls no deeper than 0.5 mm in the shaft's part but on
    2% of them (`joints.grip_clear_mm`, `joints.grip_bite`; so not pushed into the fingers, tilted across the channel or wider
    than the opening) (a fist touches a handle on little of either); seated out of the ring, it is
    asked for the usual contact. A grip's evidence carries `grip`, what that check read: `through`
    (`held_as_pin`), the first check that `failed` (`outside` the shaft's ends or opening, `no_wall`, or
    `wall_bite`), and the ring's `wall_samples` with the share of them biting deeper than 0.5 mm (`wall_bite`). The coarse spin-and-slide grid reads the other part's field for 64 settings at
    a time (`COARSE_BATCH`), each rotation built once per spin. Each part is first searched against its structurally suggested parents and the
    other free parts; only a part that no solid chain of joints or rods ties to the root is searched against
    every root part, and so is a part whose anchoring chain the chosen tree could not use;
  - *cut faces* (`source: "cut"`, the joint tier): a flat face of at least 40 mm² (on a small part, at least 5% of
    its material surface and never under 4 mm²: a fly cut into body and thorax) pressed onto another part's flat
    face of the same outline, normals opposed, turned and shifted in the plane where the outlines fit (the two
    faces of a planar cut: a statue split at the neck, the waist or the shoulders, whatever orientation each piece
    was stored in). A face sculpted as two or more planes bent against each other by at most 4° (a belt's top) is
    also offered whole, besides its planes, when every plane lies within 4° of the whole face's (`cuts.flat_merge_deg`;
    a finely tessellated curve is no bent face). The whole face and its planes are one surface: none counts as a
    further face met by another, and an edge on one takes them all (`evidence.shared_sites`). A flat face a mesh broke into pieces (sliver or flipped triangles in a sculpt's cut cap: a hand's wrist) is one face again: pieces of at least 1 mm² in one plane are joined across every triangle whose corners all lie within 0.005 mm of it (`cuts.flat_shard_mm2`, `cuts.flat_exact_mm`; a curved surface has no such triangles), pieces wound either way, each face grown from one piece (two faces near one plane but apart stay two; a plane is split into its connected pieces once, and every later piece on it reads its own there); it faces the way its largest piece does. Faces are paired when their areas are within 12% and outline lengths within 15% (lengths are not compared on faces under 40 mm², whose outlines are dominated by their triangles' steps), and proposed
    when the mean outline distance is at most 3% of the face's size; the fit scores up to 1.5 (none at 3%) on top
    of the joint score of the posed pair's contact and penetration, so a close outline fit outranks contact and a
    loose one does not. A part that meets its partner on several flat faces at once is seated by all of them
    (feet on their footprints, a waist in its skirt's opening, debris in the hollows it was cut from): when, in a
    pose, another of the part's flat faces is opposed to one of the partner's, within 1 mm of its plane, centred
    within a quarter of its size, within half its area and overlapping it (half the smaller face's samples on the
    larger) (`evidence.faces_met`), each pair may fit loosely (areas within 30%, lengths within 35%, outline
    distance up to 12%), and each further pair met (two at most) adds 0.8. A face that is its part's print face
    (in the project's plate layout it faces down, within 5°, at the lowest point of the material left once its cutters apply, within 0.3 mm: designers
    lay a cut part on its cut face) adds 0.2 per side (`evidence.print_face`, child then parent). When the child is a
    piece of the parent's import that Studio edited (`<file>.stl_N_A`, `_B`, `_Boolean`: a cut or Boolean re-centred
    it, so its saved offset says nothing, but it kept its import's orientation) and both have saved poses, the turn
    the cut pose gives the child relative to the parent is compared with the saved view's, scale stripped
    (`evidence.saved_turn_deg`); a pose within 2° of it is borne out by the source file (`evidence.saved_turn`),
    scores 0.5 more and is kept ahead of the other spins. An unedited piece's offset places it already, and every
    piece of a file shares a turn, so for those the turn proves nothing. This picks the
    right one of the spins a symmetric outline allows (a fly's thorax set back on its body facing forward, not
    turned 180°). A round or square face fits at several
    spins, so the near-equal fits are tried too, and the spins that would set another face of the part on a
    footprint of the same height, size and distance, or that would turn a side face of the part to face a
    wall of the same size, however close to the first fit. Each pose is checked on
    its own (fit, penetration either way), and the three best distinct valid spins are each offered (those whose connectors meet, whose turn the source file bears out or that seat the part first, then by score) (they share the
    pair's faces, so one at most is used): a spin that meets more faces but collides leaves the first fit standing,
    and a spin that collides with a third part leaves the next spin to the tree. Every face a seat stands on
    is taken (`evidence.more_sites`), so no other part is put on it. Matching faces alone prove no cut (two boxes share a face size): an edge counts as solid only when
    a pocket or peg on one face meets one on the other in the edge's pose (a dowel hole its twin, a peg its pocket:
    `evidence.connector`; a connector on one face only, or turned away by a symmetric outline, does not count), a
    further face pair meets, or the child sits in a seat (`evidence.seated`, below); without any of these the
    part is still put back, but the tree is a judgment, never solved, and the part still gets the wide joint
    search. The pair may overlap
    up to 0.9 mm along the seam (pieces split from a sculpt often do: a cape's lining sunk into the torso it lies
    on), the depth and the 2% share the audit allows any pair, either way; deeper on more of either part's surface
    rejects the pose. A face another root part already covers is not offered, a face takes one partner, and parts
    alike in shape (mirror twins) are not paired;
  - *the layout's turn*: every candidate between two parts the saved view posed records the turn it gives the
    child against its parent in that view (`evidence.layout_turn`, degrees); within 5° it scores 0.5 more
    (`LAYOUT_TURN_*`; not on top of a saved turn its import bears out, nor for resting contact, which keeps the stored
    turn by its making). An exploded view lays its parts apart but
    leaves each facing the way it faces assembled, and a joint that happens to keep that turn is unlikely by chance.
    When the best proven cut face (a connector or a further face met, scoring at least 0.8) of at least 3 parts, and
    of at least 80% of the parts that have one, keeps that turn within 5° (`orientation_kept`,
    `root_report.orientation_kept`), the view kept every part's orientation. With no saved frame relating two parts,
    the same test reads each part's stored turn against every other part (a file that kept the assembled
    orientations but saved no places), and when it holds, the parts are read as one frame from then on; the root is
    then merely the largest part and may itself have been laid turned (a cape laid flat to print): when its best
    proven cut with a part that kept its turn turns that part more than 20° and scores at least 2.0 (as a trusted
    joint must: every attachment onto the root then turns with it), attachments onto the root are measured from that
    cut's turn (`root_laid_with`). In such a view single faces fitting as loosely as a
    seat's (areas within 30%, lengths within 35%, outline distance up to 12%) in that turn are offered as cuts too
    (`evidence.layout_fit`: a beard's face left rough against the chin it was cut from), and every candidate turning
    its part more than 20° from it is dropped (`LAYOUT_KEPT_*`): a peg that fits a pocket only upside down is a
    coincidence of shape. A cut that keeps the layout's turn within 5° is borne out by the saved view, as a cut keeping an edited piece's saved turn is (`evidence.layout_kept`; not a bare cut). In such a layout each part also offers its flat faces under its own size floor, down to what the smallest free part's floor is compared with, so a small part's cut can meet the small face it was cut from on a large part (an ear on the side of a head: 17 mm² against 13 mm², where the head otherwise compares faces of 40 mm² and up). A part every candidate within the saved frame (resting contact aside) turns further was itself turned in the layout (a candidate whose partner is outside the frame says nothing of the turn and stays) (a hand laid on its wrist to print) and keeps its cut faces and its solid joints (a joint of own score 0.8 or more (`tree.solid`) that is not an empty plug: a peg in its socket says as much as a cut face, whatever turn the layout gave it) (`turn_kept`); such a cut is borne out too when its outline fits within 0.3% at one spin and at no other within 3% (the loosest fit offered as a cut), every spin basin refined (`evidence.one_spin`: the face it was cut from, met the one way it can be; a square or round face fits alike at several), and its face fits no other face, on that parent or another, within 3% (`face_rivals`). Once the tree is chosen, a part it leaves unattached, or holds only as a leaf by an
    attachment turning it more than 5° from that turn, rests in its saved orientation where it fits closest
    against the assembled figure (every placed part where the tree put it; `rest_on_figure`, edge
    `evidence.rests_on_figure`), when that rest is clearly best (1.25 times its best on any other part) and, for a
    held leaf, scores more than the attachment it replaces. Hanging chains and what hangs from them are neither moved nor rested on (their pose was chosen for their load). The rest gaining most goes first (a leaf's score less the edge it replaces) and the figure grows with it
    (glasses on the face, then their arm against them). Every seat on every part is compared; a rest that would take
    a placed part inside the resting one is none; when the parts the root reaches through proven edges (and the root), at least 5 the saved view posed, on at least 3 separate saved levels (each starting over 5% of their span above the last: parts on two shelves fix no line), relate their saved heights to their assembled ones by a rising line (median of pairwise slopes, more than half of them within 10% of the figure's height of it: a layout that kept its parts' order up the figure, `layout_heights`), a rest further than that from the height the line predicts is none either (a moustache laid out at the head's height does not rest on the belt); a spare variant and a part bearing out a saved frame's place stay
    where they are. Close alternatives were compared with the tree before its rests, so any rest drops them; a moved leaf's agreeing interfaces go with it, a leaf that may still move carries no rest (once none will, the leaves left as they were carry them), and the best rest goes first (glasses on the face, then their arm on them) unless resting the parts the tree left out first rests more of them (then the order ranking higher, as the tree choice ranks, is kept). A unit the tree left out that a rested part joined splits where it did; posed boxes use only the vertices the faces use. A rest is proof only when it holds the part in a seat (`evidence.seated`, the seat rule above: glasses on the bridge of a nose) that no other seat on the same part rivals (within 1.25 times its score, over 1 mm away: either of two eye sockets; `evidence.seat_rivalled`); any other rest is not (`proven`, `weak_edges`) and stays a judgment item; a part
    with no clear rest stays unattached;
  - *bridge* (rods): a rod-like part (a chain, a pole) reaching end to end between two parts of one saved frame,
    each end within 1.5 mm of its piece and its middle touching nothing (members the frame's validation found
    sunk are left out); one edge per meeting, either way. Each meeting records what the rod's end meets on its
    piece (`meets`): an open pocket (its end in it or at its mouth), a peg along the rod reaching past its end into
    it (not one merely touching a solid end), or a flat face at least as large as the rod's end, within 35° of square
    to the rod and under its end (a cut face or a seat). Of the rod's poses (either way round, each spin) the one
    whose ends meet more of these is taken (a rod with a collar at one end, or on one side), then the one that
    reaches closest. A rod whose length merely matches the
    gap meets nothing there, and that meeting is not solid;
  - *contact*: a part with no saved place, kept in its stored orientation, moved to where its surface rests
    closest against the root (a translation grid, then a translation-only seat), scored by the share of its
    surface in contact. A resting place a root joint already explains is left to that joint, unless the rest is seated and the joint proves nothing itself (the same place and turn, or a turn that puts 90% of the part's surface where the joint does, as a round peg spun in its socket). A rest, or a cut pose,
    in which the part touches its partner (within 0.3 mm) over at least 30% of its surface, the contact's normals
    turned every way (the least eigenvalue of their moment at least 0.1: 1/3 when spread evenly, 0 on a flat face),
    holds the part in a seat that closes round it, so it cannot slide off any way without lifting (a faceplate over
    a helmet's front, an eye-slit insert in its slot): such a rest or cut is proof (`evidence.seated`: the share and
    that eigenvalue; it adds 0.8, as a further face pair met does), where a part lying on a flat face or a pair of
    flat faces of one outline is not; nor is a part that meets the other's surface because the two share their
    volume (a duplicate at the same pose: stepping 0.6 mm into the other part from the contact finds this part's
    material over half of it). A free part or saved
    group that no evidence ties to anything outside itself (a singleton saved alone, a featureless trio) rests
    against every other part, root or free, each in its own frame (rests already found against the root are
    compared with these, not taken as a tie). It keeps only its rests on the one part where its best rest scores
    at least 1.25 times its best on any other. A tiny part that rests about as well anywhere (a fly's body or
    wing), or that no surface takes at all, gets none: it stays unattached (at its saved place in a diagnostic preview) and is listed as a judgment
    item to place by hand, not hung on an arbitrary surface. In a file that kept its parts' orientations with no
    saved frame (above), the fit search replaces resting contact (`assembly/fit.py`, `evidence.fit`): each free
    part against every other part, turned as stored (read through the root's laid turn), every translation scored
    at once by an FFT correlation on 0.75 mm grids, coarser by steps that halve the cells for a pair whose
    correlation would pass 48M cells (`fit_max_cells`), and every pair coarser while all pairs together would pass
    4G cells (`fit_total_cells`, about three times the most any regression model needs). Surface on the other's
    shell counts; either part deep inside the other counts 3 times against. The 48 best local peaks, 2 mm apart (a
    flat top gives one), are checked on 1500 surface samples and the best 8 refined to 0.125 mm on 6000, through
    halved steps from a coarser grid (surface within 0.3 mm of the other's, less 3 times the surface deeper than
    0.5 mm and 3 times the share of volume inside the other times the area). The part with less surface is the one
    moved, a pair's places are offered both ways, and each scores 2.5·a/(a + 200) for the
    contact area a it found in mm² (a small part touches as large a share of itself anywhere; a part's true place
    is where it meets its neighbours over the most surface), less 20 times its deep share, plus 0.8 when seated
    (`FIT_*`). Contact stays unproven unless seated.
  - *saved layout*: a saved frame the root left out (one file split into pieces whose import joins nothing the
    root's frame trusts: a statue's smoke wisps) is borne out when the own evidence of two of its members (a joint
    or a cut each, onto root parts) moves them the same way, within 1 mm at both parts' centres and 5°: two
    unrelated interfaces agreeing with the frame's layout are no coincidence. Every member then gets a `saved` edge
    onto that root part at that move (`evidence.kind` `saved layout`, `evidence.borne_out_by` the two), scoring the
    two pieces of evidence together, counted once per tree however many members hang by it and whether the witnesses also hang by their own edges (two witnesses claiming one connector site bear nothing out, nor does a peg that fills none of its pocket; their own scores, without any twin bonus), so the frame hangs whole and a member with no evidence of its own goes where
    its file puts it instead of on a weak joint of its own. Moves at one place but turned apart are offered
    separately. Every edge of a layout takes both witnesses' connector sites, reserved once for the layout
    (its edges and the witnesses' own edges share them; no other attachment may take them), and a layout edge
    proves nothing unless the tree places both witnesses by its move (`evidence.witnessed`, checked again once
    chains hang, when a hung tree that keeps every layout witnessed is taken over one that loses one; otherwise
    a judgment item). The pieces of a print layout are members of no such frame, so their saved poses bear nothing out. The layouts are found afresh after a late wide search. Placed so, the frame keeps its file's overlaps as deep
    as the audit allows any pair (0.9 mm on 2% of a surface: a wisp sculpted half a millimetre into the base).
- **Hanging.** A rod of four or more separate pieces (a chain of links) is flexible: once the tree is chosen,
  the rod and what lies beyond it are turned about the rod's end at the part it hangs from, as low as they go
  under gravity (-Z of the saved frame), also turned about the hanging direction (a lopsided payload may fit
  only at some turns), without reaching below the floor (the root's lowest point) or into a placed part; among
  equally low poses the one nearest the body wins. A chain held at both ends does not hang; its fixed pose, and
  whatever hangs from it, is checked against every other placed part, and a collision counts as a chain with no
  free pose. Chains in series hang from the root
  outward. While units are joined during the search, only pairs on opposite sides of a chain skip the collision
  check, since hanging changes their relative pose; parts that turn together with a chain are still checked.
  If a chain finds no free pose, the next tree attaching as many parts is tried.
- **Material.** Negative volumes are cavities, not material. Contact, penetration and collision shares are
  measured over each part's material boundary (the faces its cutters leave plus its cavity walls, faces buried in
  or glued against another of its volumes excluded; a face two volumes share facing the same way counts
  once; closed shells welded at a vertex or an edge are separate volumes), weighted by area; so are touching, port linings and the twin descriptors (whose volume is the
  union's). A cutter cuts only its own object: an insert of another object seated in a
  socket keeps its material in the group's fields and exact distances (a cutter that merely meets another
  object's face, as cut connector mouths do on the cut face, changes nothing there; one engulfing an insert
  too thin to hold a point 0.3 mm deep does reach it). Whether a cutter reaches a piece is decided by
  subdividing their common box on exact distances, not by samples, so a small overlap of two long diagonal
  parts is not missed.
- **Selection.** A forest beam search picks the collision-free tree (checked both ways for every move; a part
  seated against another, pressed in no deeper than 0.9 mm on no more than 2% of its surface and with what lies
  deeper than 0.3 mm at most a quarter of its surface within 1 mm of the other's, is not in it: two chains of edges
  that meet again close with that much play, as a sock reached through the pants pressed into the shoe on the
  base, `tree.seat_touch_mm`, `tree.seat_overlap`; a pair whose surfaces pass is checked on volume too: more
  than 2% of a part's material deeper than 0.9 mm in itself, read at up to `tree.inner_keep` (600) points
  drawn `tree.inner_tries` (4,000) at a time in its box, up to `tree.inner_rounds` (4) draws (a thin diagonal rod
  fills little of its box), and not read on a part with fewer than `tree.inner_min` (50) such points, lying deeper than 0.3 mm inside the other is a collision, as two
  identical dowels placed one on the other are, though their surfaces coincide and no surface point is deep in
  the other; a pair the caller lets go deeper (a cut's or joint's own pair, to `0.9 mm`) is checked on volume at that depth too;
  a rest on the assembled figure and a hanging chain's payload are checked the same way, either way round (a small
  placed part inside a large resting one is a small share of the large one's volume); the final collision audit
  adds the same check and reports it as `volume`, and the failure or judgment item
  names that share of the volume) that
  attaches the most parts, then has the fewest edges short of proof (resting contact outside a seat, weak joints, cuts with no
  pocket or peg, rods whose end meets nothing: a solid joint beats a closer-fitting flat-face match for the same part), then the highest total
  confidence of the edges that reach the root (a sub-assembly the tree left out counts for nothing, though the search ranks partial states on it so it can grow before it attaches), where each pair of placed parts the tree did not join but whose poses reproduce one of their solid
  candidates (a joint scoring 0.8, a cut with a pocket or peg; the part's centre within 1 mm and turned within 5°)
  adds 0.25: a second designed interface the arrangement brings together on its own confirms it (`agreeing` in the
  report; each close alternative carries its own count, and the close-alternative margin compares these totals).
  A candidate on a connector site the tree already fills does not count, nor does a pair on or beyond a
  flexible chain, which moves when the chain hangs. Least of all, part names count: each edge whose two parts'
  names name neighbouring things (a hand and an arm or a wrist, an arm and a shoulder, a hat and a head, a shoe and
  a leg, a held weapon and a hand, two pieces of one thing) adds 0.1, and one joining a part named for the left
  to one named for the right takes 0.1 off, counting at most two edges either way over a whole tree (so two trees'
  names differ by 0.4 at most, under the 0.5 close-alternative margin) (`names` on the edge, `named` on each close alternative; the judgment
  item says which arrangement the names favour when they differ). Names are read as words (camel case, digits and
  punctuation split them, and a side letter before a word: `LHand`) in a few languages and by substring in Chinese
  and Japanese. A part is read by its object's name, or by its volumes' names when the object's says nothing and
  they all say the same (a head with its eyes says nothing); a name the vocabulary does
  not know (digits, file names, sculpting tool names) says nothing, so it only ever breaks near ties
  (`p3d/assembly/names.py`). At each step the beam keeps the 12 best-scoring partial trees plus the 4 with the fewest edges short
  of proof and the 4 that rank highest counting the solid evidence they already bear out (on the root, or within a
  sub-assembly not yet attached), so many close-fitting poses that prove nothing cannot crowd a lower-scoring solid joint out before the
  final choice, and the 4 with the strongest evidence however few parts they hang on the root yet (`tree.sub_beam`): a
  handle gripped in a fist is a sub-assembly until the arm is placed, outranked meanwhile by the handle hung weakly
  on the root directly. Twins (mirror-image pairs) borrow structure from each other, and a connector site is
  used by one joint only.
- **Audit.** Every pair of placed parts, root members included, is audited: a part more than three collision
  depths inside another fails the result unless a chosen joint joins the two.
- **Verdict.** A tree is `solved` only when every part is attached, all placed parts form one piece and every edge
  is solid: a joint, cut or contact scoring below 0.8 before any twin bonus (a small part touching on a few mm², a
  large part held by a sliver of its surface) is a judgment item, listed with its parts and that score, and so is
  a cut-face edge with no pocket or peg meeting across its faces, no further face met, no saved turn of its
  import borne out, no seat and no fingerprint ("flat faces only"), a
  peg-in-pocket joint whose peg fills under 10% of the pocket ("its peg in no pocket": contact and lining around
  an empty pocket prove no joint, and such a joint never spares a part the wide search), or a rod's meeting where
  its end meets no pocket, peg or flat face. A fingerprint is a long outline matched very closely by one face pair
  alone: both faces 200 mm² or more, a mean outline distance of 0.004 per mm of the face's size or less, and every
  other pairing taking either face, and the same pair at another spin (a rectangle fits two ways), fitting at least
  three times worse (and no closer than 0.004), with no dowel hole or peg on either face that the pose leaves
  unmatched. See `fingerprint` on the edge.

  A joint scoring at least 0.8 can anchor a part during the search. The verdict requires a score
  of at least 2.0 (`tree.trusted_joint`) for that joint to support a part on its own. A tree whose
  only warning concerns such joints retains its rank when compared with the previous stage.
  It still needs review.

  A warning can include `carrying [3, 4]`. Removing the attachment would disconnect those
  other parts from every root in the selected graph. The IDs describe the reach of the
  uncertainty. A second path to a root keeps a part out of this list.
- **Parts not attached.** A free part the chosen tree does not attach is named in a judgment item (its id and
  object name), besides `unattached`, so the verdict text says what is missing.
- **Close alternatives.** Another tree the search kept that attaches as many parts, scores within 0.5 of the chosen
  one (above or below it) and joins some part to other neighbours, its surface more than 2 mm from where the chosen tree puts it (95th
  percentile both ways, less the samples' spacing), or keeps a part's neighbours but moves it more than 2 mm on
  what holds it (an insert in the other of two sockets on one host; a part carried along by the part it hangs on
  does not count), means the evidence does not single out one arrangement: a
  judgment item (`close_alternatives`, listing the parts, how far they move and both scores). The same pair
  joined from the other side at the same pose, a pin turned about its own axis, and alike parts swapped between
  their places (together they fill the same space within 2 mm, and every volume matches in filament colour,
  type and profile, painting and placement within the part) are one arrangement. A reseat counts only past
  0.75 of the part's narrowest width, and a move between the same sites on the same parts is the same joint. With chains, such a
  tree counts only if its chains can hang, and it is compared as it ends up; chains are hung for the four
  best-scoring such trees only (with no chains every such tree is compared). The same pair joined at another site or from the other side refines one
  arrangement and is not counted; surfaces, not poses, are compared, so a pin turned about its own axis or flipped
  end for end is the same arrangement; hanging chains, which the hanging step places, are not compared. A tree
  resting on more doubtful edges than the chosen one (weak edges and joints under 2.0)
  needs stronger evidence even when the scores are close.
- **The designer's photos.** When there are close alternatives and the project carries pictures of the finished
  model (`Auxiliaries/Model Pictures`), they weigh in (`p3d/assembly/photos.py`). In each photo the model is told
  from the background (a smooth background fitted from the border in; a photo where the "model" covers over 60 %
  of the frame or reaches more than two edges is a busy scene and says nothing) and each model pixel takes the
  nearest filament colour in L\*a\*b\* (lightness weighted 0.4, after a white balance on the brightest pixels and
  a chroma stretch toward the palette, since a print is duller than its swatch), or none beyond 60. The chosen
  tree's parts, as surface samples in their filament colours, are drawn by an orthographic camera (turn, tilt,
  roll, scale, shift; the model's +Z or +Y up, the two ways modelling tools store it) fitted to the photo: a sweep
  of turns every 15° and tilts of 0, 15 and 30°, then a simplex refine of the best four. A photo scores the
  pooled overlap (intersection over union) of each filament colour, weighted 0.7, plus the silhouette's, 0.3,
  times the share of the samples inside the frame (a camera cannot crop away a part placed far off);
  under 0.35 it is not a usable view (a hand-held shot, a collage). A part with negative volumes is sampled as
  printed (its faces outside them and their walls inside it, within its share of the sample budget); photos are
  reduced to 320 px while decoding; a project with colours painted on faces is not
  judged (a part is then not one filament colour). An alternative is compared photo by photo over the views
  either arrangement fits (a camera is fitted to the alternative too where the chosen tree does not fit, so a
  wrong chosen tree cannot discard the photos that contradict it); both are refined from the same cameras on the
  same samples and each keeps its best. A tree that attaches other parts than the chosen one (as many, not the
  same) is not compared, and when no close tree is comparable no photo is fitted. The graph's verdict is
  checkpointed before the photos are judged, and again with them; `close_alternatives` and `photos` stay in
  `graph_stage` when the placement result is kept. The report gets `photos` (each photo's score and camera, the
  usable count and the mean of the first fits) and each alternative its `photos` (the views compared, both
  scores on each, and both means over them after the same refine: `score` and `chosen_score`); with at
  least two views compared, an arrangement that scores higher on every one is named in the judgment item ("the designer's photos favour ...").
  The photos inform the person judging; the tree is still chosen by the joint evidence.
- **Spare variants.** Every attachment of an unattached part with no saved place is tried again on the chosen
  tree. If none fits (parent placed, connector free, no collision either way) and the strongest would sink into
  a placed part alike in shape (similar size and spread, and at least 80 % of its surface within 2.5 % of the
  part's size of that part's surface once their principal axes are aligned: a plain mug beside the decorated one the figure holds;
  where two principal spreads nearly coincide, as a cube's, the axes are arbitrary, so 120 turns spread over all
  rotations are read and the best three refined by closest-point fitting), the part is an
  alternative to that part, not a part the engine failed to attach: it is left out and reported as a spare
  variant, a judgment item. A diagnostic preview still shows it at its saved place, and the graph drawing lists
  it in its tray; a regular preview goes without it. A spare imported as a file of its own (its object named
  `<file>_N`, as Studio names an import's pieces, from a file its twin and no placed part comes from: a plain mug
  beside twenty pieces of the figure's file; its twin must be named for a file too, or the two may be one) is an alternative the designer shipped. It is still left out and
  listed under `spare_variants` with its `own_file`, but it is not a judgment item.
- **Cut faces left apart.** After the tree is chosen, flat faces of at least 40 mm² (on a small part, the same smaller
  floor the cut faces use) on two placed parts are compared:
  a pair whose outlines match face to face (mean outline distance at most 1.5% of the face's size, areas within
  12%), both bare (less than half of each within 1 mm of another part, less on a face under 40 mm² in proportion to its size) and at least one carrying a pocket or peg
  that nothing fills is the two faces of a connector cut never put back together: a judgment item
  (`parted_faces`). Parts alike in shape (twins, copies) are not paired; an open feature on a face with no
  matching face (an eye socket, a decorative recess) raises nothing.
- **Previews.** A regular preview needs every part attached. With `--diagnostic-preview`, unattached parts are
  shown at their saved-frame pose (non-printable, and the report says so).
- **Troubleshooting.** `--graph-out DIR` writes `graph.json` (nodes, chosen edges, all candidates with the pose each gives its child (`matrix`), and rejected
  attachments with the reason for each) and `graph.html` (a front view in filament colours with the tree drawn
  over it). The view is drawn on a depth buffer at its own resolution, in chunks of faces (`RENDER_CHUNK`), so a
  part of millions of faces costs no more memory than a small one. `P3D_GRAPH_CACHE=DIR` caches feature extraction, joint searches and fit-search places between runs, keyed by shape, by
  the engine's feature, scoring and evidence versions and by the hash of the [params](#tuned-thresholds---params)
  the cached step reads (a change to any of them misses the old entries), and re-bound to the parts of the
  current run.

## Tuned thresholds (`--params`)

Every threshold the engine was tuned on (distances, shares, weights, search widths, sample counts: about 280) is
a field of `GraphParams` (`p3d/assembly/params.py`), not a constant in the code, so the engine can be tuned
without editing it. Each field is named after the constant it replaced, in lower case (`graph.ROD_REACH` is
`rods.rod_reach`), with the same default, and is documented where it is defined. They come in one group per
stage:

| group | read by |
|---|---|
| `features`, `pockets` | joint features: pockets, pegs, see-through rings, round shafts; clear pockets (placement too) |
| `evidence`, `joints` | seating and scoring a candidate pose; the joint search between two parts' features |
| `contact`, `rods`, `cuts` | resting contact; rods and hanging; flat faces and cut matching |
| `layout`, `tree` | the saved frame and its layout; choosing the tree, collisions, trust, spare variants |
| `placement`, `bridges`, `saved` | rigid placement, grouped validation, frame recovery; bridging parts; decoding the saved view |
| `whole`, `photos` | whole-model checks; judging arrangements by the project's photos |

- **Files.** `p3d params` prints every param as JSON (`p3d params FILE` prints a file merged onto the
  defaults, `--changed` only what differs). A params file holds any subset, `{"rods": {"rod_reach": 2.0}}`:
  missing keys take the defaults; an unknown group or key, a value of the wrong kind (a fraction for a count), or
  one outside its domain (a count or spin step under 1, a divisor, search stride or seating band of 0, an up-axis
  index outside the six axes, any negative value; the angle, colour-distance and name-cap thresholds in `params.MAY_BE_ZERO` may be 0) is an error before any
  work. `p3d assemble --params FILE`, or `P3D_GRAPH_PARAMS=FILE` when there is no
  `--params`, runs with it; in Python, `assemble_project(..., params=GraphParams.from_json(path))`.
- **Report.** `params` in `assembly-report.json` (and in every checkpoint) holds the params' `hash`; when they are
  not the defaults, also the `changed` params and every value (`values`), enough to run the same thresholds again.
- **Caches.** Each cache key holds the hash of exactly the groups its step reads: feature extraction
  `features` and `pockets`; the joint search those plus `evidence` and `joints`; resting contact `evidence` and
  `contact`. A changed threshold misses the old entries, and a change elsewhere (the tree search, cuts,
  placement) keeps them. The feature, scoring and evidence versions are code versions, bumped only when an
  algorithm changes, never for a threshold.
- **Not params.** Limits that bound memory or batch work without changing a result (byte caps, batch and chunk
  sizes, thread counts, grid cell caps), the `--effort` budgets, the name vocabulary and the code versions stay
  constants and are not hashed.
- **Scope.** The params are in force for the whole run, process-wide (the worker threads read the same values):
  one set at a time per process.

## Progress and memory

Progress lines carry elapsed time, peak resident memory and, where `/proc` reports it, the resident memory now
(`[  49.1s   1830MB (now 1210MB)] ...`), plus a load line
(volumes and faces), and are written line by line: a run killed for time or memory still shows the stage it
reached. They cover validation and fine contacts, the preview writer (`writer:` lines at the XML and archive
boundaries, with sizes) and, in the assembly graph, each part's feature extraction and joint search (before and
after, with its candidate count, the time each stage of the search took (`samples`, `coarse`, `fine`, `scouting`,
`polish`, with the settings tried) and the bytes the in-process geometry caches hold: features, pockets, pieces,
surface indexes). After the joint searches, each long graph stage logs as it starts and when it ends, with its
seconds: saved layouts (and again after a wider search), the tree search, spare variants, close alternatives, rests on the assembled figure, the
collision audit, and connected pieces with cut faces left apart. The tree search also logs each beam step (states,
moves tried, states grown and kept, the most parts any kept state attaches), and a line at least every
`PROGRESS_SECONDS` (60 s, `graph.py`) inside a long step, so a run stopped by its time limit there shows how far it got. The surface-index cache is bounded by entries and by bytes (`INDEX_BYTES`, 1 GiB). The feature, piece and pocket caches are
least-recently-used caches bounded by bytes (`recess.BoundedCache`: features 512 MiB, pieces 256 MiB, pocket regions
256 MiB, and 512 MiB of the fields held for pockets), and are emptied after placement's recess search, before the
graph stage; an evicted entry is rebuilt with the same padding, so it gives the same answer. External tools' output
keeps its first and last 2^20 characters (`OUTPUT_HEAD`, `OUTPUT_TAIL` in `tools/base.py`).

`assembly-report.json` is rewritten atomically (temporary file, then rename) as each stage starts: `load`,
`placement`, `placement (loose parts)`, `validation` (with the group decisions so far), `placement result`, `assembly graph`,
`assembly graph result` (before the graph is drawn), `preview export` (or `authoring-frame recovery`, then `penetration audit` or `authoring-frame verdict`). Each
checkpoint has `status: incomplete`, `accepted: false`, the stage in progress as `stage`, what the finished stages
decided (`placement`: method, status, groups; `graph_stage`: status, root, tree, unattached parts, judgment items,
failures, components, bare cut faces, close alternatives), during the assembly graph its joint searches so far (`graph_progress`:
each part's pass, seconds, candidates and stage times, and the parts the pass has not reached; rewritten after every
search and when a widened pass starts), and
`stages`: when each started, how long it took and the peak memory then. A checkpoint is never a verdict: its
`status` ranks below every real one. The finished run replaces it with the full report, which keeps `stages`.
The first checkpoint is written before the project is loaded, so an earlier run's verdict in the same `--out`
never outlives a run that was killed. The preview 3MF is also written beside its target and renamed. It is
written as a stream: the main model member is held once, as bytes, and its kept resources (meshes some projects
embed there) are written from it span by span; every other member is copied member to member, so a large mesh
is never held whole.

Exact surface-distance queries process their candidate pairs in bounded batches (`SurfaceDistance.BALL_PAIRS`), so
points deep inside a large part never gather a large share of the whole surface at once; the search for the
nearest surviving point of a cut-away face builds its candidates a bounded number of faces at a time
(`contact.CLIP_FACES`). Their cost follows the sample spacing: every face keeps at least its centroid, and faces
longer than the spacing get up to half the sample budget on top, so one long sliver on a part of millions of tiny
faces no longer coarsens the whole part (and with it every search radius). The fine-contact verdict searches
exactly only up to the deepest depth it judges by (three line widths plus a layer); past that, the fast field's
depth (within a voxel) is reported. The bridge search scores its candidate batches in parallel but builds each placed piece's
distance field once, shared by every batch: the field of a whole figure is the search's largest allocation.

Distance fields and the pocket and peg searches use an exact distance transform that keeps scipy's values without
its float64 temporaries (`sdf.edt_squared`: about 16 bytes a voxel at the peak instead of 60), and a field's
surface sums are accumulated over its surface voxels only. A part's pockets are searched at every closing radius
on one field, padded for the widest. Between placement and the assembly graph, placement's surface indexes are
dropped and freed memory is returned to the system (`telemetry.release_memory`), so the graph starts from what is
still held rather than placement's peak.

Feature extraction on dense meshes (millions of faces) costs time and memory in proportion to the faces, not to
the faces times the pieces or the pockets. A field samples its surface a block of faces at a time
(`sdf.SURFACE_BLOCK`), marks its surface voxels on the grid and finds each sample's voxel by a search, rather than
holding every sample's corners and coordinates and sorting them all; the per-face properties of a mesh (normals,
areas, centres, volume) are computed `model.FACE_BLOCK` faces at a time; the shell split sorts a piece's edges
once. A connected piece holds only the vertices its faces use (`contact.compact_piece`).
The split groups faces in one sort. To measure how much of a pocket the other pieces
occupy, the engine compares the parity of the whole mesh with that of the current piece.
It builds one inside test for the whole and one per piece, using a grid fitted to the
triangles (`inside.fitted_cell`). Very dense meshes and many similar parts can still
exceed a practical memory or time budget.

For a mesh with many disconnected pieces, scanning the full face array for every
label repeats the same work. Unused vertices can also create empty labels.
Sorting the labelled faces once and remapping vertices bounds each subsequent
operation by the size of its piece. Building a separate triangle index of every
piece's siblings would retain almost the whole part once per piece. The parity
comparison avoids that duplication. A fixed cell on a densely triangulated face
can still leave a ray testing many triangles per cell, which is why grid size matters.

When comparing changes, use the same input, settings and caches. Record triangle and
piece counts, peak memory above the loaded mesh, elapsed time per stage and any
partial result. Compare the actual placement and contact results as well as speed.
See [the regression plan](ROADMAP.md).

## Layer analysis (`p3d layers`)

`p3d layers project.3mf --out work/layers.json` slices the geometry itself (exact cross-sections, rasterised) for
every part on every plate, and measures:

- first-layer contact;
- mid-air island starts;
- overhangs beyond the project's support threshold;
- sub-line-width regions.

It does not generate G-code or supports. Bambu Studio's CLI remains the authoritative G-code generator, run
sandboxed on Linux (`p3d slice`, no Docker needed). Use `--plate N` (repeatable) to limit plates and `--pixel`
to change the raster size (default 0.2 mm).

## Worked example

Build and inspect [a synthetic disc and peg](ASSEMBLY_EXAMPLE.md). Then compare
the four controlled placements in the [assembly case study](ASSEMBLY_CASE_STUDY.md).
The same transform can produce a correct seat or complete burial, depending on the cutter.
