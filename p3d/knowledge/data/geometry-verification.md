# Geometry and fit verification

## Mechanical edits

State axes in physical language relative to the part, receiver and bed. For example, +Z points upward
from the build plate, +Y points away from the wall and the finger approaches from −Y. Confirm ambiguous
directions before editing.

Measure the feature that controls fit. Overall bounds alone can miss a local obstruction. Useful
evidence includes diameters at several depths, wall thickness, clearance along the insertion path,
minimum gap, contact-area samples, and signed displacement along the mating normal.

For a targeted change with unchanged topology, compare face connectivity and count displaced vertices.
Report maximum and mean displacement plus the affected coordinate ranges.

Before scaling, classify dimensions as decorative, structural, or interface-critical. Scale decorative
form as requested while rebuilding holes, adapters, twist tabs, keyed recesses, mounting patterns, and
fit clearances to explicit target dimensions. Confirm that every mating feature still corresponds
numerically.

When a request names an overall measurement, identify the physical feature that actually controls fit
and expose that as the parameter. Prefer a direct local change over coupled derived changes. If exact
size conflicts with strength or minimum printable thickness, report the conflict and recommend the
sturdier compromise.

State which measurement is meant in each case — radius versus diameter, radial versus diametral
clearance, center-to-center span versus outside width, wall thickness versus contact-lip overlap, and
feature location versus the direction its active face points. If the first interpretation changes the
wrong side or gap, return to the fresh source and isolate the intended surface before trying another
transform.

When an approved interface-only test is justified for a tight fit, choose the smallest sample that
proves the actual unknown. A partial arc or cross-section can test the radial profile, Z contact points,
wall thickness, and local slope, but it cannot prove that a complete circular opening passes over the
mating object. For an axisymmetric bore, use a short full-circumference ring with the final bore, entry
bevel, wall, material, orientation, and slicer settings to test diameter and the intended
pass-through/stop behavior. For features near one extrusion line or one layer, also verify the path in
the slicer preview.

For a rotational body, inspect cross-sections at the bottom, every profile transition or inward
decorative peak, the seated-object height, and just below the top bevel. Report the minimum internal
diameter and remaining radial wall at each constriction. Keep the load-bearing rim overlap separate from
wall thickness and from any decorative inward projection.

## Narrow walls beside internal cavities

For a slot close to an irregular outer contour, measure the shortest edge-to-edge distance between the
cavity and outer section loops at relevant depths, including corners and geometry transitions. An
axis-aligned gap or overall bounding box can miss the thinnest location. Map that location into the
exact final G-code and inspect the extrusion widths, perimeter continuity, and gap infill across the
wall on the first layer and representative higher layers.

The configured wall-loop count does not guarantee that many distinct lines from each opposing boundary.
A narrow wall may contain fewer perimeter lines plus gap fill. Assess the deposited paths and the part's
load/support-removal conditions together. A successful print supports preserving that design and process
combination. The local thickness remains specific to that combination.

Check for opposite-side breakthrough at the base, each transition and the top. Inspect every thinner
section that a representative higher layer would miss.

## Assemblies

Use connector centers only for an initial pose. Accept a placement only after checking actual surfaces.

1. Match connector axes and keyed geometry.
2. Seat mating surfaces to the intended clearance or overlap.
3. Check for disconnected or floating parts.
4. Check unexpected interpenetration separately from intentional press fits.
5. Inspect front, rear, left, right, top, bottom, and isometric views.
6. Confirm the layer preview contains continuous printable contact where required.

For a keyed peg or socket, check the connector axis, angular key, and broad seating plane together. A
small nearest-point distance alone can describe a side touch or accidental collision. Distinguish
intended clearance, press-fit interference, and a tiny slicer-safe overlap at the seating plane.

Treat connectivity and complete seating as separate acceptance gates. A contact graph can be connected
only because a rim or sidewall touches while the intended broad mating faces remain visibly apart. For
planar or nearly planar joints, identify the opposing face clusters and report their signed separation
or overlap along the seating normal, including the relevant face area or coordinate spread. Use
`p3d mating-plane` when the mating faces are planar enough for this test. Reject a joint when perimeter
contact supplies the low nearest-point distance but the broad-face residual exceeds the intended fit.
After seating, use only the smallest justified overlap and recheck the full silhouette from multiple
views.

For a child seating vertically down onto a parent, use a world-space direction from child toward parent.
Both inputs must describe their posed geometry in the same frame, or provide the relevant transforms
explicitly.

```sh
p3d mating-plane parent.stl child.stl --axis 0 0 -1
```

Inspect the selected plane clusters. Use `--parent-plane-coordinate` and `--child-plane-coordinate` to
select the intended faces if another parallel surface dominates. The coordinates are projections onto
the normalized seating direction. In this example, a face at Z = 5 mm has a plane coordinate of −5 mm.
Signed separation is the parent coordinate minus the child coordinate. A positive value indicates a gap
and a negative value indicates overlap. Apply `--max-separation` and `--max-overlap` only after defining
the intended fit. For curved seats, sample both surfaces in both directions and measure the area over
which the intended gap holds.

When the user supplies a screenshot of a local seam, reproduce its approximate camera angle and crop
during verification. Use a temporary contrast color to identify which part owns an exposed ledge or gap,
then confirm the accepted pose again in final colors and in wider views. A full-figure render alone can
hide a small local seating error.

For a surface insert, also measure the rear mating surface or rim against the receiving cut and inspect
whether the visible face stands proud, sits flush, or is buried. A few near-contact vertices can pass
while most of a plate floats in front of the receiver. Combine perimeter-depth residuals, surface
coverage or occlusion, and several oblique views with the nearest-point check.

For a plate, cap, mask, or lid over a hollow receiver, validate visible-face coverage separately from
contact. The intended decorative/front face must occlude the complete opening in the required views,
with enough controlled overlap for the receiver rim to hide the insert sidewall. When the insert has a
thick or ridged sidewall, register the crease where the visible face transitions into that sidewall to
the receiver's matching crease across the full perimeter. The outer hull or rear edge is a different
boundary and can align while leaving the whole sidewall proud. Reject poses where only a sidewall
touches, the solid's convex hull covers the opening while the visible face does not, or the part sits
inside the hollow and leaves the receiver wall exposed. Keep any already-fitted child inserts rigidly
attached while adjusting this parent-to-receiver relationship.

Require a connected contact graph for the finished assembly. Every decorative insert must connect to its
intended parent, and every structural part must participate in the main component. Small face or eye
inserts are solved only after the head or receiving shell is accepted.

When the original part frame and mating cuts agree, preserve that frame even if the pose looks unusual
from one angle. A fist, tab, or insert may intentionally tuck into another surface.

## Converting a physical multipart model into one printed object

Treat the creator's original print/assembly plan as a baseline constraint. A model designed as flat,
support-free plates can become a materially different manufacturing problem when assembled upright
before printing. Record which source faces were bed-supported, which parts were intended for physical
assembly, and which requested one-print changes create new overhangs or support dependencies.

Verify three independent graphs for the proposed one-piece print.

1. **Assembly/contact graph.** Every part reaches its intended parent with correct seating and visible
   boundary.
2. **Structural/load graph.** Hidden flanges, tongues, sockets, underlaps, or bridges connect every
   rigid part to the main body with continuous printable cross-sections.
3. **Support/deposition graph.** Every first unsupported model region has a stable path from the bed
   through support base, trunk/branch, interface, and model contact.

Begin the deposition graph with measured plate contact for every volume. Record actual near-horizontal
contact area and first-layer ownership. Do not infer support from a volume's minimum Z or
combined-object bounding box. A volume starting above the plate or touching it only at a point/tiny
facet must have a verified support route or a different orientation.

Use `p3d bed-contact` to measure horizontal areas in the actual build pose. Check which volume owns each
first-layer path. For a region above the bed, trace any support or previously deposited model material
back to the bed in the final slice.

Connectivity in one graph does not prove the others. A visible seam can be perfect while the hidden
joint is disconnected. A repaired mesh can slice while a tall single support remains a physical single
point of failure. Mark any support whose loss would orphan a hand, limb, ring, or other feature as
critical, and compare its exact base, height, branch width, interface layers, and contact footprint
against at least one safer orientation or reinforcement candidate.

For multicolor seams, preserve the visible face and place controlled structural overlap behind it.
Reject exact coplanarity, isolated point contact, arbitrary deep sinking, and hidden bridges that cannot
produce redundant lines at the selected nozzle width. Validate solid multi-views, cross-sections,
bidirectional contact coverage, and sliced continuity. If source defects prevent a direct watertightness
result, do not upgrade a repair inference into a one-piece claim.

## Assembly ordering algorithm

Do not confuse 3MF component order, filament order, or color precedence with geometric assembly order.
Start with `p3d assembly-report project.3mf` and build a constraint graph.

1. Inventory each part's bounds, bounding-box center, name, filament, build transform, saved
   `assemble_item` transform, and saved offset.
2. If each mesh is centered near its local origin, assembly rotations are near identity, and
   `saved transform translation - saved offset` is the same global translation for every part, treat the
   saved offsets as a strong rest-pose candidate. Verify this hypothesis against the mating surfaces. If
   the pattern holds for nearly every part but a few offsets are absent, zeroed, or inconsistent,
   preserve the coherent majority and mark only those outliers unsolved.
3. Represent parts as nodes and connector, cut, symmetry, and mating-surface relationships as weighted
   edges.
4. Anchor the largest stable central or bed-supported part.
5. Solve high-confidence keyed connectors and broad mating surfaces first.
6. Validate the current parent-child joint numerically and visually before using that child as the basis
   for another placement. Do not propagate an uncertain transform.
7. After a joint is accepted, collapse the parent and child into one rigid subassembly. Match the next
   receiver by transforming that whole subassembly. Never freeze a child in world space while moving its
   parent.
8. Preserve every accepted internal transform. Reopen an earlier joint only when new numerical, sliced,
   or multi-view evidence directly disproves that joint. Difficulty solving a later receiver alone gives
   no reason to reopen it.
9. Add smaller inserts, decorative surfaces, and ambiguous symmetric pieces only after their receiving
   parent is stable. When bilateral parts are equivalent, solve and accept one side first, then use its
   mirrored geometry as a candidate constraint for the other side.
10. Generate more than one candidate for ambiguous edges and score connector-frame error, surface gap,
    unintended penetration, floating contact, and orientation consistency. Compare candidates without
    changing already-accepted internal joints.
11. Accept the result only when the contact graph is connected, every structural joint passes its
    separate seating gate, and numerical contact checks, multi-view inspection, and native layer-preview
    or slicing evidence all agree.

For a missing major-shell pose, solve seating against the anchored body first, then require continuity
with adjacent shell sections and full silhouette/perimeter agreement in all views. Do not disturb
already coherent source-offset placements merely to simplify the search for one missing transform.

Keep geometric acceptance and printer-layout acceptance as separate results. Use the connected contact
graph, source-relative topology, byte-preserved meshes, and all required views to judge assembly
quality. If native slicing later fails only because the assembled footprint, nozzle-specific reachable
bands, supports, or prime tower cannot share one plate, record a print-layout limitation without
reopening validated joints.

Before applying a requested rotation, state whether the named axis belongs to the part's local frame,
the receiver's frame, or the assembled world/build frame. In row-vector 3MF math, a local rotation
composes on the part side and a world rotation composes on the assembled side. Verify the convention
with a known point or axis before relying on the multiplication order.

Keep hand-tuned transforms specific to the model and test the general algorithm independently. Ensure
every exposed adjustment parameter actually changes the resulting transform and add regression checks
for this.

Record missing parts, unresolved alternatives and unavailable checks. A diagnostic preview may contain
gaps, collisions or unplaced components shown in their original frames. Keep it separate from any
production project. A complete preview marked `needs_judgment` still requires human review.

## Functional mounts and loaded parts

Trace force from the payload to the machine, wall, or base. Prefer supported triangular load paths,
broad reaction surfaces, diagonal ribs, and positive anti-lift retention over a long unsupported
cantilever. Check vibration, thermal exposure, material creep, fasteners, cable or PTFE routing, moving
envelopes, ventilation, and service access.

For linkages, flexures, and print-in-place mechanisms, trace motion as carefully as force. Verify input
direction, output direction, required stroke, mechanical advantage, flexure strain, the complete moving
envelope, and a physical clearance tunnel from actuator to linkage. A visually connected arm does not
prove that it presses the output in the required direction.

Do not infer physical compatibility from a slicer's printer profile or from the fact that a printer can
manufacture the file. Verify screw spacing, mounting interfaces, and clearance against the actual
machine or a confirmed exact model.

When a mount reuses an existing appliance part, model the complete assembled stack including the printed
adapter. Check which thin feet, forks, screws, or lips actually enter the gap and keep gussets or thick
reaction features outside restricted clearances.

## Evidence language

- Say `syntax/static check` when only source parsing or dimensions were checked.
- Say `visual fit check` when renders were inspected without numerical proximity or collision analysis.
- Say `mesh/topology check` when a mesh analyzer measured the exported geometry.
- Say `native slicer validation` only for a successful native check. State whether Studio loaded the
  artifact for inspection or completed a slice. Loading alone cannot validate toolpaths.
- Say `settings preserved` only after the relevant 3MF members were compared byte-for-byte.

Report physical fit, print quality and long-term performance only to the extent actually observed. Keep
each claim tied to the exact revision and settings checked.
