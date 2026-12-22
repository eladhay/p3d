# Bambu Studio and 3MF workflow

## Safe local CLI

Prepare a new project from an approved template and job file with
`p3d build-3mf job.json --out model.3mf`. For an existing project, preserve the supplied file and work
on a copy. Give archival, diagnostic and production files distinct names. Keep projects, profiles and
slice outputs in a private workspace outside the distributed source tree.

The Studio runner supports a separately installed official Linux AppImage extracted for native execution
under Bubblewrap, or a locally prepared container with networking disabled and the workspace mounted.
Use the reviewed runtime and keep isolation enabled. Use a dedicated workspace with only the required
files. Native information and slice checks use a task-local data directory and a fresh slice output
directory. Run these commands from the workspace containing the selected model.

```sh
p3d bambu --datadir "$PWD/work/bambu-info-data" --info "$PWD/model.3mf"
p3d slice "$PWD/model.3mf" --out "$PWD/work/bambu-slice" --datadir "$PWD/work/bambu-slice-data"
```

The wrapper refuses an empty invocation so it cannot accidentally open or disturb the GUI. Do not reuse
the normal application data directory for automated checks.

Headless slicing uses a virtual X display (Xvfb) for OpenGL plate thumbnails. If isolation or display
setup fails, resolve the runtime problem before evaluating the model. Use a new output directory for
each attempt because the slice wrapper clears known stale slice artifacts from a reused directory.

For slicing, require exit status zero, `return_code` equal to `0` and `error_string` equal to
`"Success."` in `result.json`, and the expected new G-code files for the requested plates. Inspect
native diagnostics even when files exist. Retain and report warnings even when slicing succeeds. Count
layers and confirm intended filament IDs and toolpaths. A successful `--info` check confirms loading
only. Neither check establishes the machine setup or physical print success.

Slice the untouched source as a control when practical. If both source and edited copies fail for the
same incompatible bed, printer, nozzle, or filament setting, do not attribute that failure to the mesh
edit. Preserve the original settings in the archival copy. If a print-ready copy needs one compatibility
change, make only that change and document it explicitly.

## Generated CLI presets

When generating custom process or filament JSON for CLI export, resolve the selected preset's
inheritance chain and apply only the intended overrides to those effective values. Verify required
filament vectors are populated for every supplied filament. An inheritance-only fragment can leave
required values missing during flush-volume calculation (`get_min_flush_volumes`). If this fails,
inspect the resolved settings and filament vector lengths before retrying. Diagnose graphics
initialization separately. Preserve the selected printer, process, materials and colors, then validate
the exact generated package and its effective settings using native `--info` and an isolated slice.

## Archive preservation

Inspect the project before editing. Trace model members, component references, nested transforms, build
instances, plate layout, part IDs, extruder assignments, paint and assembly metadata. Resolve repeated
instances in their own frames. Use `p3d edit-3mf` for a bounded vertex edit in a selected mesh member.
Check whether other components share that mesh. For a mesh-only change, require the same archive-member
set and unchanged `Metadata/` members unless a specific metadata change was authorized.

```sh
p3d three-mf-report original.3mf
p3d assembly-report original.3mf
p3d three-mf-report original.3mf --compare edited.3mf --require-same-members --require-unchanged-metadata
p3d assembly-report edited.3mf
```

Compare the hashes of all untouched members, including those outside `Metadata/`. Recheck geometry,
paint, transforms and assignments on the edited project. If a metadata edit was approved, constrain any
exception with `--allow-metadata-change` and the exact member path. Review that member's actual
differences independently.

Check these records explicitly.

- `Metadata/project_settings.config`
- `Metadata/slice_info.config`
- `Metadata/filament_sequence.json`
- `Metadata/cut_information.xml`
- object transforms, component references, build items, and filament/extruder assignments

Generic 3MF libraries may understand the standard geometry but omit Bambu extensions. Use them for
read-only validation unless a round-trip preservation test proves otherwise.

If plate count or plate membership changes, remove or regenerate stale plate thumbnails, slice metadata,
and relationships. Check for references to deleted plates. An embedded thumbnail may remain stale after
a mesh-only edit. Disclose that limitation and preserve unrelated metadata.

## Targeted quality changes and accepted presets

Distinguish changing a numeric layer height from selecting a complete quality preset. A preset can also
alter shells, infill pattern/density, support gaps, speeds, and acceleration. Diff the complete saved
and effective settings against the accepted project, then validate the actual final combination. If the
user intentionally retains the broader preset, preserve it. Do not silently substitute an earlier
minimal-change trial or keep treating the accepted differences as accidental drift.

## Creator process control and failure-oriented slice review

When a downloaded model includes a creator 3MF, guides, or cached plate data, use that project as the
process control before creating a printer-compatible production copy. Inventory the creator's plate
orientation, support strategy, wall generator, shell count, surface patterns, infill, speeds,
resolution, and model-to-filament roles. Separate those from machine-specific printer/nozzle/plate
fields and from generic fields that were never exercised, such as a prime-tower flag on separate
single-color plates.

Use the intended machine, nozzle, build surface and filament profiles. Treat model-specific creator
choices as orientation-specific controls. Revalidate them before porting when the production
orientation, assembly strategy or support plan changes. A resolution, wall generator or infill choice
that preserves a textured surface when printed flat can create excessive internal microsegments when
printed upright. A similarly named machine preset may discard the creator's detail and surface choices.
Evaluate the actual values before keeping or replacing them.

Classify each difference between the control and production settings.

| Category | Example and action |
| --- | --- |
| Retained creator intent | Keep the surface pattern if it still produces the intended texture. |
| Current-machine substitution | Select the actual nozzle and compatible plate profile. |
| Necessary production deviation | Rework supports for a changed orientation and record the reason. |
| Unintentional drift | Investigate an unexpected speed, infill or wall change before proceeding. |

When project settings are edited in the 3MF archive, update the effective override bookkeeping required
by Studio, then run an isolated native slice of the exact file. Verify intended values in the exported
effective settings and in the final G-code `CONFIG_BLOCK` with `p3d gcode-report --expect-settings`.
Supply a JSON object of setting names and expected serialized values. Treat the final package hash and
its embedded G-code as the production control. If a required value cannot be verified there, or the
headless result contradicts the saved project, inspect the exact copy in Studio.

Use the actual output file reported for the plate. Each invocation below expects one G-code stream,
either a standalone file or a package with one embedded stream. Here the output is called
`plate-1.gcode.3mf`. Select layer numbers present in that stream.

```sh
p3d gcode-report plate-1.gcode.3mf --result work/bambu-slice/result.json --expect-settings expected.json
p3d layer-render plate-1.gcode.3mf --output-dir work/auto-layers
p3d layer-render plate-1.gcode.3mf --output-dir work/seam-layers --layers 1,2,3
```

Keep generated reports and paths private. Check the exact final project, settings, material activations,
warning messages and representative layers on every plate. Investigate unexplained totals by extrusion
role before accepting the slice.

For every supported model region, trace the generated support as a dependency chain.

1. bed contact and base footprint
2. trunk/branch height, width, walling, and collision exposure
3. transitions and branch junctions
4. dense interface layer count and footprint
5. the exact model region that becomes printable above it

Mark a support critical when its failure would orphan a model feature or produce sustained mid-air
extrusion. Tall, narrow, single-route supports need an explicitly compared alternative such as
reorientation, a wider/slower branch, more interface redundancy, a manual enforcer, or a separate
physically assembled part. A successful native slice and empty warning string do not establish support
stability. A preset name such as `tree_hybrid` identifies a requested style. Inspect the exact generated
interface paths because a style change can remove or relocate dense interface layers.

From `result.json` and G-code, report total time, model-and-support/main grams, total grams, non-main
overhead, Prime Tower time, Flush time, logical material activations, and per-filament totals. Compare
optimization variants only when geometry and all unrelated profiles/settings are controlled. Reduce
unnecessary material roles and activations before weakening or disabling restart protection. Prime
Saving can preserve substantial material while fixed swaps, travel, and tower framework remain.

Label unavailable statistics explicitly. Compute non-main overhead as `total grams − main grams` only
when both totals use the same plate scope and definition. Check whether support, brim or other
categories are already included. Avoid double-counting time or mass from overlapping categories.

Do not assign a support, infill, brim, or permanent-model role to a color merely to consume a depleted
spool. If the chosen plan uses a partial spool first, limit that choice to equivalent physical sources
already mapped to one required logical material. When support is mechanically critical, avoid using it
as a purge sink merely for waste reduction unless the exact compatible materials, generated paths, and
failure consequence have been reviewed.

## Multipart and multicolor assembly

- For complex full-volume recoloring of one sculpted mesh, first identify semantic parts from connected
  geometry, creases, ridges, recesses, and modeled seams. Use position only to seed selections. Derive
  the boundaries from the actual surface. Render the proposed parts in high-contrast diagnostic colors
  from multiple views, including close-ups of ambiguous interfaces, and obtain approval of that
  identification atlas before propagating the accepted surface regions inward into closed printable
  color volumes.
- Keep separate color solids as parts of one multipart object. Do not fuse them into a single mesh
  unless losing separate filament assignments is intentional.
- Inspect both the standard 3MF component graph and Bambu assembly metadata. A saved assembly pose can
  be an exploded view. Check the assembled pose separately from the build layout.
- Audit transform provenance before recombining nested 3MF parts. Label each mesh, component,
  top-object, build, and assembly transform by its source and coordinate frame. Never apply an offset
  measured in an authoring frame to geometry that is still in a plate-local or component frame. If
  normalizing a component frame, apply the correction consistently to every volume in that logical part
  and carry already-fitted dependents as one rigid subassembly. Verify the result with a known point or
  axis and the relevant mating-face normals.
- Run `p3d assembly-report` before discarding saved metadata. Locally centered meshes plus identity
  assembly rotations and a constant transform-minus-offset translation are strong evidence that saved
  offsets encode the intended common pose.
- Assess saved-offset evidence for each part. When a clear consensus reconstructs most parts and only a
  small minority has missing, zeroed, or inconsistent offsets, retain every coherent placement and solve
  only the outliers from keyed seating, broad mating surfaces, silhouette coverage, and
  neighboring-shell continuity.
- Align parts by matching connector/cut geometry and mating surfaces. Verify gaps, intersections, and
  floating pieces numerically and from multiple views.
- Preserve source object frames when matching connector geometry supports them.
- Confirm the intended colors survive into sliced toolpaths. Use `p3d layer-render` on the exact final
  G-code for filament-color evidence, and report color-change count and purge implications when they are
  material.
- Preserve visible color boundaries with hidden structural overlap behind the seam. A shallow coincident
  face may look correct yet remain structurally ambiguous. Require continuous overlapping toolpaths
  without letting one color break through the intended visible perimeter.
- Do not treat slicer mesh repair as proof that a multipart body became one watertight load path.
  Validate the repaired/exported mesh when available or inspect exact cross-sections and continuous
  toolpaths across every bridge, then label any remaining connectivity as inferred.
- If a reference profile or source is available, verify that it matches the exact model and revision
  before using its transforms or dimensions. Preserve applicable credits and permissions. Keep
  unapproved designs and media outside shared examples. See `geometry-verification.md` for seating and
  support checks.

## Surface color, logos, and text

- Preserve native per-face painting when only surface color is requested. Confirm the painted regions
  and filament mapping in exact sliced toolpaths using `p3d layer-render`. Preserve painted triangle
  attributes when a direct mesh adjustment does not need to touch them. Use Studio Layer Preview only if
  the headless renderer cannot represent a required path or mapping field.
- Follow the receiving mesh's modeled creases, depth basins, rails, and badge boundaries. A reference
  image identifies what a feature represents. It does not justify painting a flat projected substitute
  over different 3D contours.
- Per-face paint quality is limited by the local triangulation. If boundaries stair-step or cut across
  large triangles, prefer selective local subdivision or feature-preserving retopology. Preserve
  surrounding boundaries and normals, measure volume deviation, and validate topology afterward.
- A raised logo, relief, SVG, or text element must be a part of the target multipart object and must
  overlap or embed into the receiving surface enough to create printable contact. A separately
  positioned top-level object may be dropped to the bed or flagged as floating.
- When a decorative emblem should behave like the model's native skin, replace or subdivide the
  receiving surface and form the shallow relief there. Repeatedly sinking an unrelated shell deeper is
  not a substitute for continuous printable skin.
- Keep separate parts when distinct filament assignment matters. Boolean-union only when a
  single-material fallback is acceptable.
- For Hebrew, other right-to-left scripts, unsupported fonts, or complex multiline text, import an SVG
  whose text has been converted to vector outlines. Do not mirror live text to fix direction because
  that also mirrors glyph shapes.
- Imported SVGs and slicer text may default to excessive depth. Set an intentional shallow depth, make
  the text or SVG a part of the receiving multipart object, and use a negative part for engraving when
  appropriate.
- Check emboss or engraving depth against the receiving wall thickness and inspect the opposite-side
  layers to ensure it does not break through unexpectedly. For two-sided decoration, measure the minimum
  remaining wall where the two designs overlap.
- When a model is scaled substantially, reassess its saved wall count, infill, support, and top/bottom
  settings even if the 3MF metadata remains byte-identical.

## Dual-nozzle mixed-material efficiency

Dedicated nozzles remove most same-melt-path color or material flushing, but they do not make the prime
tower pointless. After a nozzle has been parked, retracted, cooled, reheated, or allowed to ooze, the
tower gives it a sacrificial place to restore extrusion pressure and shed residue before its first model
line. Consider both restart quality and color contamination. This matters most when the first
post-switch path is a thin functional wall or flexible interface.

- Verify the intended material-to-nozzle mapping in the saved project and generated G-code. UI color
  alone is not proof. Confirm active filament IDs, nozzle-change directions, nozzle diameters, and that
  each material's model paths use the intended nozzle.
- Validate the selected plate against every active material, including material that reaches the plate
  only through a prime tower, brim, purge line, or support. A plate warning can therefore be caused by a
  material absent from the model's first layer. Change the plate only to a surface/profile compatible
  with all bed-contacting materials, then re-slice and confirm the warning clears.
- Do not redirect purge into model infill, support, or another object when the materials have poor
  mutual adhesion or deliberately separate structural roles. Saving waste is not worthwhile if it
  inserts a weak, incompatible material into the load path.
- Before recommending a small mixed-material print, report nozzle-change count and `model`, `tower`, and
  `total` grams for each active filament. Also report tower share of total mass and tower-to-model ratio
  per material. A modest model can consume more flexible material in the tower than in the functional
  insert.
- For each material, calculate the tower share as `100 × tower grams / total grams` percent and the
  tower-to-model ratio as `tower grams / model grams`. If a denominator is zero, report the absolute
  masses and mark the ratio undefined. For a synthetic example with 3 g of model, 6 g of tower and 10 g
  total, the tower accounts for 60% of total use and twice the model mass. Reconcile the remaining 1 g
  separately.
- Compare efficiency variants with identical geometry, filament profiles, densities, plate, and process
  settings. If reported model grams change, investigate the profile or slicing difference before
  crediting the whole delta to the tower setting.

Try the printer's supported prime-saving mode before disabling the tower. It reduces restart extrusion
but does not remove nozzle swaps, travel, temperature transitions, wiping, or the tower framework, so
time savings may look small even when material savings are substantial. Re-slice and compare grams as
well as time. Retain the full-prime archival project and treat the reduced-prime result as accepted only
after the intended print shows clean restarts and intact functional features.

Prime-mode terminology and placement vary by version and printer profile. Labels such as `Purge mode` or
`Prime Saving` may differ or be unavailable. Verify the effective sliced setting or the current
application before relying on a label.

If fixed swap overhead still dominates, only a geometry, orientation, material-zoning, or separately
assembled insert change can reduce the number of nozzle changes. Obtain authorization for the resulting
redesign.

## Slice-level printability

- Manifold geometry can still begin new islands in mid-air. Measure real horizontal bed-contact area per
  volume and inspect the first deposited layer of each body as well as every separated ring, tab, slot
  roof, decorative projection, and support interface. Minimum Z or bounding-box contact alone is not
  evidence of a stable base.
- For modeled texture or a major orientation change, compare path-length distributions by extrusion role
  with the creator/source control. Use `p3d toolpath edited.gcode --control original.gcode` on the
  corresponding standalone G-code files. A dense field of very short outer-wall paths may be intentional
  surface fidelity. A large new increase in sub-line-width internal-solid or sparse-infill segments is
  an orientation/process warning that needs explanation or redesign.
- Check that every thin ring, flexure, tail, letter stroke, and one-line wall produces a continuous
  extrusion at the selected nozzle and line width. Arachne can help, but the exact final G-code toolpath
  is the acceptance test. Inspect it with `p3d layer-render` and add explicit layers beyond automatic
  selection when needed.
- Inspect top and bottom closure per plate or part. Infill and wall count do not replace top layers.
- Confirm wipe-tower placement after changing plate contents or colors, and report large tool-change and
  purge counts before recommending a multicolor print.
- Separate assembly acceptance from single-plate production layout. A correct, connected assembly may
  still fail the final multi-extruder printable-area check after Bambu generates a complete toolpath
  because an originally separated design spans nozzle-specific strips or leaves no practical prime-tower
  region. Report that as a print-layout limitation, never as a successful native slice, and stop
  optimizing plate logistics when the user has prioritized model quality.
- When inspection and production needs diverge, keep a strict settings-preserved archival assembly and
  make a clearly named testing variant with only the minimum authorized setting change, such as
  disabling the prime tower. Audit and disclose that exact difference.
- Bambu's reported `number_of_parts` or a mesh library's connected-component count may not equal the
  intended logical part count. Report both semantics when they differ.
- Cached source metadata can hide an inherited open edge or overlapping face until a rebuild forces
  recalculation. Compare the untouched source and edited topology before attributing a warning to
  painting or a mesh edit.

These procedures cover offline preparation and validation. Keep the final file separate from the source,
and treat any physical operation as a separate decision requiring explicit approval.
