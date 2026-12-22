# Geometry and fit verification

## Measure the interface

Choose axes relative to the part, receiver and bed. A bounding box cannot establish
clearance. Measure the relevant opening at several depths, check its narrowest section
and trace the complete insertion path. Distinguish radius from diameter and radial
from diametral clearance. For a bore, measure the entry bevel, transitions, internal
protrusions and stop face. Keep the bearing lip overlap separate from wall thickness.
A partial section can test a contour but cannot prove full-circumference clearance.

Measure the shortest distance between cavity and outer section loops, including
corners and depth transitions. Map the thinnest locations into the final sliced paths.
Count actual perimeter lines, any gap fill and opposite-side breakthrough. Verify
the base, transitions and top. A configured wall count does not guarantee that every
narrow section receives that many lines.

## Recover an assembly

1. Run `p3d assembly-report`. Inventory mesh and component frames, bounds,
   transforms, offsets, cuts, names and material assignments. Plate order and color
   precedence tell you little about mechanical assembly order.
2. Test whether local centering, rotations and saved translation minus offset agree
   across parts. Retain a coherent subset as a hypothesis. Flag outliers separately.
   Check row-vector transform composition on a known point before rotating a part.
3. Anchor a stable parent. Solve unambiguous keyed joints first. When several poses
   are possible, compare connector axes, key rotation, seat residuals, coverage,
   penetration and orientation. A low nearest-point distance can be a side touch.
4. Check each joint before using it to place another part. For planar faces, use
   `p3d mating-plane` to measure signed separation or overlap along the seating
   normal. Establish that both broad surfaces participate. Distinguish an intentional
   press fit from unexpected interference. For curved surfaces, sample both directions.
5. Treat accepted parents and children as one rigid unit. Preserve internal transforms
   while moving the unit. Solve small inserts and ambiguous mirrored features after
   their parent is stable. Reopen an accepted joint only with specific contrary evidence.
6. For covers, check that the intended visible face occludes the opening and that
   matching rim creases agree around the perimeter. A hidden rear wall can touch while
   the front sits proud. Compare orthogonal and oblique views plus seam close-ups.
7. Require a connected contact graph and verify all intended joints. Record missing
   parts, unresolved ties and unavailable checks. A diagnostic assembly preview can
   still contain gaps and collisions. It is unsuitable as a print project.

## Turning an assembled pose into a one-piece print

Keep the original separate-part layout available. Evaluate three different conditions.

- **Assembly.** Each intended pair seats correctly, with the expected clearance and
  visible seam. Exclude accidental collisions and floating components.
- **Structure.** Every rigid region joins a load-bearing path through printable
  cross-sections. For multicolor boundaries, put any justified overlap behind the
  visible surface. Check hidden tongues, backing flanges and sockets in the actual
  paths. Automatic slicer repairs alone cannot establish a watertight connection.
- **Deposition.** Measure horizontal contact area per volume. Follow each unsupported
  start through its support interface, branches and base to the bed. Identify features
  depending on a single branch. Compare reinforcement or a safer orientation.

Report layout constraints separately. A project can have acceptable geometry while its
supports, reach limits or purge tower still prevent a usable single-plate slice.
