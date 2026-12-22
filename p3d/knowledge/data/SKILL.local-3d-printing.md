---
name: local-3d-printing
description: Design, edit, assemble, color, inspect and validate local 3D CAD and print files using deterministic mesh checks and optional OpenSCAD and Bambu Studio tools. Covers SCAD, STL, OBJ, PLY, GLB, 3MF, functional and decorative parts, component integration, multipart figurines, multicolor assembly, mesh-only edits, scaling with fixed interfaces, clearance checks, slicing and offline preflight.
---

# Local 3D Modeling and Printing

Use the local engine and its configured applications. Prefer numerical and native-tool evidence over visual confidence. This workflow stops at offline preflight. Use only task data approved for the selected tools. See [agent privacy](agent-privacy.md) before opting into an external model.

## Core workflow

1. Re-read the supplied source. Record its project-relative path, modification time, byte size and SHA-256 before extracting or editing it. Keep full paths and diagnostic details private.
2. State the physical coordinate convention and intended print orientation before changing geometry. Use millimetres as the default unit for dimensions, clearances, layer heights, and reports. Present a concise measurement contract covering every relevant outer and inner dimension in X, Y, and Z, plus wall or mating-feature thicknesses. Use physical names such as width, depth, height, bore diameter, and wall thickness alongside axis labels.
3. Correct ambiguous or nonstandard terminology gently and teach progressively. Lead with plain language, add the CAD/mechanical term in parentheses with a one-line explanation, and reuse it consistently without overwhelming the user. Show the interpreted feature and direction, and explicitly verify the interpretation before a fit-critical geometry change. Do not interrupt for harmless wording differences, but never require the user to translate the request into CAD language unaided.
4. Preserve the source. Put temporary extractions, renders, logs, and slicer data under the task's `work/` directory. Put only final deliverables under `outputs/`.
5. Make the smallest requested change. Preserve approved visualizations, unrelated geometry, multipart structure, filament assignments, and print settings.
6. Run the verification ladder below. Report exactly which levels passed and do not overstate a static or visual check as collision validation.
7. Separate the editable source, output and record of what passed. Retain lessons only when they are reusable and supported by evidence. Never store model-specific transforms, private file paths or one-off dimensions as general rules.

## Choose the path

- For `.scad`, use `p3d openscad` for syntax, ECHO/AST/CSG diagnostics, parameter overrides, STL/3MF and offscreen PNG exports. Confirm the selected native or container runtime and isolation. Work under the dedicated workspace root or set `OPENSCAD_WORKSPACE_ROOT` to an explicit, narrow containing directory.
- For model renders use `p3d views` (matplotlib, headless). It needs no graphics service.
- For STL, OBJ, PLY or GLB meshes, use `p3d mesh-report` before and after edits. Use `p3d compare-meshes` when topology or vertex preservation matters.
- For Bambu 3MF projects, read [bambu-3mf.md](bambu-3mf.md), then use `p3d three-mf-report` and the isolated slicing workflow. See [headless-bambu-evidence.md](headless-bambu-evidence.md) for saved observations, HMS and Auto Refill interpretation. [Bambu safe print](SKILL.bambu-safe-print.md) covers preparation and preflight only. The engine has no live printer access. Never infer actual routing or a successful print from a preview.
- For new designs, scaling, targeted geometry changes, mechanisms, decorative integration, or physical print feedback, read [design-and-modification.md](design-and-modification.md).
- For an independent secondary slice, OpenCascade-based scripted CAD, or an independent MeshLab topology opinion, read [automation-toolchain.md](automation-toolchain.md). Keep Bambu Studio authoritative for Bambu production projects.
- For fit, clearance, connector alignment, multipart assembly, or multicolor work, also read [geometry-verification.md](geometry-verification.md). Start Bambu assembly recovery with `p3d assembly-report`.
- For a design, assembly or workshop task that uses hardware, magnets, lighting, adhesives, solder or protective equipment, read [component-inventory.md](component-inventory.md). Build a local component bill of materials (BOM) from stable item IDs. Distinguish shipment evidence from verified stock and do not anchor a fit-critical interface to an unmeasured item. Keep private inventories outside the workspace and model conversation.

## Verification ladder

1. **Freshness** Tie the source timestamp, size, and SHA-256 to the file actually edited.
2. **Dimensions** Report overall outer X/Y/Z, every fit-relevant inner X/Y/Z or diameter/depth, wall and mating-feature thicknesses, bounds, volume, part count, and expected cross-sections or clearances. Separate user-measured values, derived values, nominal CAD dimensions, and predicted as-printed dimensions.
3. **Topology** Check watertightness, winding, positive volume, degenerate faces, duplicate faces and disconnected bodies.
4. **Change scope** Compare topology, vertices, archive members, and protected metadata to prove unrelated content stayed stable.
5. **Fit and visuals** Inspect front, rear, left, right, top, bottom, and isometric views. Measure mating-surface contact and gaps. Do not rely on centers or a single screenshot.
6. **Layer behavior** Measure actual horizontal bed-contact area and inspect the first deposited layers for every model volume. A bounding-box minimum at Z=0 is not bed support. Inspect first-supported layers, floating islands, thin-feature continuity, opposite-side breakthrough, walls, top/bottom closure, supports, and wipe-tower placement. Treat every support-dependent feature as a load path from bed contact through base, trunk/branch, interface, and model contact. Identify whether one failed support would orphan a model feature. For highly textured geometry or a changed orientation, compare path complexity with the source control and investigate excessive microsegments in internal solid and sparse infill as well as surface walls. Check layer-height quantization in Z and line-width or wall-count quantization in X/Y where they can change fit, strength, or feature survival. A warning-free slice does not prove support stability.
7. **Native application** Run the Bambu Studio information check. For a project with embedded or explicitly supplied printer settings, also run an isolated slice for the intended plates. Inspect `result.json`, the exact final `.gcode.3mf` when available, the embedded G-code `CONFIG_BLOCK`, rendered critical layers, active filaments, warnings, purge and color-change implications, logical material activations, and main versus auxiliary time and mass. When a creator project has usable process settings, slice or inventory it as the control and document every model-specific setting intentionally retained or changed. Bind the review to one final package hash and assert outcome-controlling effective settings with `p3d gcode-report`. Record absent or contradictory fields as unresolved.

When a second slicer or mesh implementation is used, report corroborating or contradictory evidence separately from the native Bambu result. A disagreement reopens the affected claim until the differing faces, layers, settings or assumptions are localized. A partial, skipped or judgment-dependent level is still open. An assembled preview is for diagnosis only.

## Learned defaults

- Distinguish an orientation illustration from a synchronized clearance model. Preserve an approved illustration unless the user asks to change it.
- For a targeted revert or geometry adjustment, modify only the requested component.
- For mesh-only Bambu edits, preserve project, filament, slicing, and cut metadata byte-for-byte where possible.
- Keep a multicolor assembly as one multipart object with distinct color regions. Boolean unions can erase their material boundaries.
- Treat a creator-supplied project as the process control. Retain the current printer, nozzle, plate, and filament profiles, but revalidate model-specific surface, detail, shell, infill, speed, and mesh-resolution choices against the production orientation before porting them. Orientation changes can turn surface-detail choices into pathological internal paths. Document every retained or changed choice and never mistake unused multicolor/tower fields on separate single-color source plates for proven creator intent.
- Treat saved assembly maps and exploded poses as clues. Use the saved-offset consistency test, then match connector geometry and actual mating surfaces to verify flush placement.
- Assemble in dependency order. Accept an anchored parent and its joint before solving attached children, collapse each accepted parent-child joint into a rigid subassembly and preserve its internal transforms while matching the next receiver.
- For plates, caps, masks, and other parts that cover a hollow receiver, require the intended decorative face to occlude the complete opening with controlled overlap behind the receiver rim. Contact, center alignment, or sidewall proximity alone is not sufficient.
- For a rigid one-print conversion, prove visible-seam quality, structural connectivity, and support reliability separately. Preserve the visible boundary while adding hidden backing flanges, tongues, sockets, or underlaps that create continuous sliced paths. Do not call an assembly one-piece or watertight when connectivity depends only on a repair inference plus a successful slice.
- Keep parts in their creator-saved body frame when that frame is supported by matching cuts or connectors. Do not flip parts merely because one view looks surprising.
- Verify that any external reference, online profile, or alternate 3MF is the exact same model before borrowing transforms, dimensions, or colors.
- When recommending a model or color plan from currently available filament, cross-check recent, independently verified stock and routing evidence. Among compatible identical sources, prefer the most depleted verified spool as primary with an identical Auto Refill reserve when the brand, material, profile, color, nozzle route, condition and combined quantity meet the requirement. Treat a configured external-spool entry as unconfirmed without direct feed-path evidence. A configured mapping cannot establish the exact installed nozzle route. Report absent or conflicting evidence.
- Never introduce a logical color into support, infill, brim, purge structures, or permanent geometry solely to consume a depleted spool. Apply partial-spool-first only among already-required equivalent physical sources for the same logical material role. Print integrity, support simplicity, and transition count take priority.
- Keep procurement state, current available quantity and fit or use evidence separate. Ordered and shipped items count as zero verified stock. Reserve verified stock against the model BOM before promising an assembled outcome, and subtract consumed, damaged or scrapped parts after assembly.
- Separate scalable decorative geometry from fixed functional interfaces. Do not globally scale holes, adapters, tabs, keyed recesses, mounting patterns, or required clearances unless that is explicitly intended.
- Preserving saved slicer settings does not mean recommending them unchanged. Re-evaluate wall count, infill, supports, layer height, and material after a large scale or structural change.
- Do not prescribe dedicated calibration coupons by default. Learn dimensional and fit corrections from parts the user already intended to print. If an interface-only test would materially reduce the risk or waste of a consequential part, explain the reason and obtain approval before adding that print.
- Let successful physical test prints override inferred fit assumptions, preserve the last working version, and change only the newly identified control feature.
- Give the user's actual controlling measurement a named parameter. Prefer the smallest direct geometry change and do not sacrifice hook, wall, or connector strength merely to hit a secondary overall dimension exactly.
- Check thin features against nozzle width, line width, layer height, and the sliced toolpath. CAD presence alone does not prove printability.
- Build a tolerance stack before fit-critical modeling. Include the measured object, measurement uncertainty, intended clearance or interference, printer or process bias, material behavior and post-processing allowance. State whether each allowance changes the CAD geometry, slicer compensation or neither. Never apply the same compensation twice.
- Use measured process bias when available. If using a zero allowance as a baseline, label the remaining uncertainty. Use verified shrinkage or expansion data for the exact material and account for any compensation already present in the slicer or filament profile. Never invent a generic percentage or apply compensation twice. Refine future decisions from physical results for the intended parts.
- For logos, paint, and shallow relief, follow the receiving model's actual contours and molded boundaries. Do not substitute a projected graphic when the request targets an existing recessed or raised surface.
- For functional mounts, trace the load path and account for vibration, temperature, positive retention, cable or PTFE routes, moving clearances, and service access.
- If visual evidence is weak, add numerical proximity, cross-section, or layer-preview evidence before accepting the result.
- Never repair a mesh automatically. Diagnose first, distinguish source-inherited defects from edit-created defects, preserve a copy, repair only when required, and re-run the complete comparison afterward.

## Bundled commands

The following commands describe the local CLI. The optional model can use only its supplied tools. Read individual guides with `p3d rules --doc NAME`.

- `p3d tool-report` reports configured application, container, isolation and analysis-environment status.
- `p3d openscad` invokes the configured native OpenSCAD binary or pinned official container.
- `p3d build-3mf <job.json> --out <new.3mf>` builds the project from meshes, per-part filament slots, orientation, plates, placement and declared overrides on an accepted settings template. It checks bed fit, height and spacing, reports nozzle-reach warnings for supported profiles and re-reads the geometry. Confirm the process and routing in the final slice.
- `p3d verify <mesh> --out <dir>` runs the verification ladder. Supply the geometry contract, comparison source and relevant slicing evidence where available.
- `p3d assemble <project.3mf> --out <dir>` evaluates assembled poses. Inspect the report for unresolved joints or ambiguity. Use `p3d layers <project.3mf>` for geometric predictions, then inspect actual deposited paths separately.
- `p3d bambu --datadir <dir> ...` and `p3d slice <project.3mf> --out <dir> --datadir <dir>` run the Linux Bambu Studio CLI with task-local data. Use separate directories per run.
- `p3d inventory list` starts empty. Use the inventory guide for explicit local stock, measurement, reservation and consumption.
- `p3d preflight <artifact> --out <dir>` creates a non-authorizing review record. See [preflight-record.md](preflight-record.md).
- `p3d live-state <saved-directory> [--output <json>]` summarizes existing local files, including reported Auto Refill groups. It makes no printer calls. Keep inputs and results private.
- `p3d config-3mf <gcode.3mf> <new-config.3mf>` derives a model-free configuration package from a sliced project. Compare settings and slice metadata before relying on it.
- `p3d gcode-report <gcode|gcode.3mf> [--result <json>] [--expect-settings <json>]` — verify package CRC/MD5, hash, effective G-code config, tools, features, and slice results.
- `p3d layer-render <gcode|gcode.3mf> --output-dir <dir> [--layers <list>]` — render exact filament- and feature-colored layer paths, with automatic critical-layer selection by default.
- `p3d approval-bundle <gcode.3mf> --output-dir <dir> --result <native-result.json> [...]` gathers hash-bound evidence for review. Inspect native time and mass, available top and isometric thumbnails, spaced toolpath views, full-bed context, first-layer or underside evidence and tool-change neighbors. Identify missing evidence explicitly.
- `p3d mesh-report <mesh> [--require-watertight] [--require-volume]` — emit a JSON topology and measurement report.
- `p3d compare-meshes <before> <after> [--require-same-topology]` — quantify geometry changes.
- `p3d three-mf-report <file.3mf> [--compare <other.3mf>] [--require-same-members] [--require-unchanged-metadata]` — validate and compare 3MF archives without rewriting them.
- `p3d assembly-report <file.3mf|extracted-directory>` — report Bambu object bounds, saved assembly transforms, and whether saved offsets form a coherent rest-pose candidate.
- `p3d mating-plane <parent-mesh> <child-mesh> --axis X Y Z [...]` — report broad-face signed separation or overlap along a seating normal so sidewall contact cannot masquerade as a fully seated joint.
- `p3d prusa --dir <dir> ...` runs PrusaSlicer for secondary geometry and toolpath comparison.
- `p3d cadquery --dir <dir> <script.py> [args...]` runs trusted Python source using task-local caches.
- `p3d pymeshlab <mesh> [...]` emits an independent, non-repairing MeshLab topology and dimension report.

If a bundled command fails after an application or Python update, run `p3d tool-report`, inspect the exact failure and revalidate the affected workflow. Keep the missing evidence visible.

## Optional assistant tool map

Use millimetres. Define the coordinate frame and print orientation before editing.
Choose the smallest change that satisfies the request. Use deterministic tools to
measure and verify the result. Report the level reached, the unresolved decisions
and the evidence for each conclusion. For a result that needs judgment, inspect
the relevant output or state which check remains open. Never turn an image
review into a claim of collision validation.

| Local task | Tool name when using the optional assistant |
| --- | --- |
| Inspect a mesh or compare two versions | `mesh_report`, `compare_meshes` |
| Read a project and test saved placement | `three_mf_report`, `assembly_report` |
| Measure contacts, bed support and clearances | `mating_plane`, `bed_contact`, `tolerance_stack` |
| Check procedures and examples | `rules`, `read_reference`, `check_bom` |
| Write a new design and export it | `write_file`, `openscad_export` |
| Prepare or reconstruct a project | `build_project_3mf`, `assemble_project`, `layer_analysis` |
| Slice with the configured local application and check the result | `native_slice`, `verify` with `native_slice` enabled when appropriate |
| Inspect the exact output and produce a review bundle | `gcode_report`, `layer_render`, `config_3mf`, `approval_bundle` |

Check tool availability locally with `p3d tool-report`.
Use a new source file under `work/` or `outputs/`. Construct a print project
from the selected template with `build_project_3mf`. For a bounded change to
an existing project, the local CLI also provides `p3d edit-3mf`. Preserve the
source and compare untouched members. Explain any manual decisions still needed.
This tool set has no printer connection. The stock check receives empty stock.
Check personal stock with a private file through the local CLI only.
