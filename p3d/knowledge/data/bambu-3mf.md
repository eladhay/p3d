# Bambu Studio project handling

## Preserve source intent

Inspect the project with `p3d three-mf-report` and `p3d assembly-report`.
Trace model members, component references, nested transforms, build instances,
plate layout, part IDs, extruder assignments, paint and saved assembly metadata.
A build pose and an assembled pose can serve different purposes. Resolve repeated
instances in their own frames before applying an edit.

Use `p3d edit-3mf` for a bounded vertex edit. Compare hashes for untouched
members, including project settings, filament sequence, cuts and slice metadata.
Recheck geometry, paint and transforms. Embedded previews and slice records may
be stale after edits. Verify the resulting project independently. Preserve the
original and distinguish archival, diagnostic and production files.

Use `p3d build-3mf` to construct a new project with an approved settings template.
Keep distinct color solids as parts of one multipart object when their relative
placement matters. Preserve face paint for surface-only edits. Compare assignment
and actual sliced paths, including small inserts. Inspect visible seams, structural
overlap and support paths separately. See geometry-verification.md.

## Evaluate process changes

Use the creator's project as a control when available. Record orientation, nozzle,
material, plate, shell, infill, support, speed and resolution choices. Identify
every deliberate override. After scaling or reorienting, compare thin features,
first layers, closure, support removal and path complexity against that control.
A textured exterior can cause excessive short paths in internal infill.

Inspect every plate with its actual active filaments and purge structures. Check
reach and bed compatibility for each material. Evaluate tool changes, purge mass,
tower footprint and time separately from model material. Compare alternatives with
the same geometry, profiles and process unless the changed variable is explicit.
Avoid redirecting purge into structural paths across incompatible materials.

## Inspect the final slice

Use an isolated data directory and new output directory. Check native diagnostics,
`result.json`, the exact sliced package, effective G-code settings, material
activations, warnings and representative layers. Inspect the first supported layer
of each region and any fine features. Investigate unexplained path totals. A
warning-free run cannot confirm support stability, machine setup or physical success.
