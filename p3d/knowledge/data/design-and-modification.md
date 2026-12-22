# Design and modification

## Set the physical contract

Record the controlling dimension, the acceptable range, how it was measured and
which surface must move. Document the coordinate convention and intended print
orientation. Separate measured values, derived constraints, nominal CAD dimensions
and as-printed predictions. Ask for clarification if two constraints conflict.

For fit-critical parts, account for measurement uncertainty, required clearance or
interference, verified process and material bias, and finishing allowance. Assign
each correction to CAD, the slicer or neither. Check existing compensation before
adding any correction. Use `p3d tolerance --help` for the hole and pin calculation.
Treat unknown bias as uncertainty. Avoid inventing a generic shrinkage percentage.

## Preserve the accepted model

Work from an identified source and write a new version. Make the controlling
dimension an editable parameter. Preserve unchanged connectors, mounting holes,
keys, stops and load paths when resizing decorative geometry. Check every mate.
Record changed vertices and their bounds, topology, displacement and material
assignments. A preserved file member and an unchanged print outcome are separate
claims.

For an inlay, follow the receiving contours and inspect both surface flushness and
the wall behind it. Decide whether paint, a solid insert, relief or engraving meets
the intent. Check minimum strokes against extrusion width and relief against layer
height. Inspect actual toolpaths on both sides. For text with complex shaping,
verify the final outlines, order and orientation.

## Check function

For a mount, trace the load to its support. Account for vibration, temperature,
creep, retention, fasteners, cables, ventilation and service clearance. Check the
whole assembly against the real interface. For mechanisms, evaluate motion
direction, stroke, leverage, flexure strain and swept clearance. For a soft insert,
verify mechanical capture and grip separately. Do not assume adhesion between
unverified materials.

Preserve physically accepted revisions with their settings. Record which interfaces
were tested, what was observed and which parts remain untested. A new variant needs
fresh checks. Discuss a smaller test piece only when it can resolve a specific
unknown before a consequential print.
