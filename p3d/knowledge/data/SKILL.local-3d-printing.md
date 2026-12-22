# Modeling and verification workflow

Use millimetres. Establish the latest source, coordinate system, orientation and
controlling measurements before editing. State every assumption affecting fit.
Preserve an accepted baseline and change only the intended geometry or settings.
Separate editable source, intermediate work, output, and the record of what passed.

## Verification ladder

1. Check source identity, timestamp, size and SHA-256. Bind results to that artifact.
2. Measure bounds, internal interfaces, walls and clearances against explicit targets.
3. Check topology, orientation, bodies and volume. Report inherited defects separately.
4. Compare before and after, including protected 3MF settings, paint and transforms.
5. Verify mating faces and insertion paths numerically. Inspect all six orthogonal
   views plus an isometric view. A render alone cannot establish collision clearance.
6. Check actual bed contact, layer continuity, islands, supports and critical thin
   features. Compare geometry predictions with deposited paths when available.
7. Inspect native application information, isolated slice results, effective settings
   and critical layers for the exact final project. Record missing checks explicitly.

For multipart projects, use assembly_report to inspect the saved pose. Treat saved
offsets as hypotheses. Verify seating before moving an accepted parent and child as
one rigid unit. Separate contact, structural continuity and support reliability.
Use geometry-verification.md for details and bambu-3mf.md for metadata preservation.
Never infer physical success from any verification level.
