# Design and modification workflow

## Translate the request into a physical contract

State the coordinate convention and print orientation, then name the exact physical feature being
controlled. Keep these measurements and constraints distinct.

- Face direction versus feature location
- Lower hook opening versus upper clamp gap
- Center-to-center spacing versus overall outside width
- Diameter versus radius and diametral clearance versus radial clearance
- Wall thickness versus contact-lip overlap
- Decorative size versus interface size

If words and screenshots remain ambiguous, make a small annotated cross-section or orientation
illustration before editing. Do not silently turn an approved illustration into a different clearance
model.

Give the controlling measurement a direct parameter. Avoid indirect formulas that shrink a strong hook,
wall, or pin merely to hit a secondary outer dimension. Confirm that changing each exposed parameter
changes the rendered or measured result.

## Measurement contract and terminology

Before a fit-critical geometry change, give the user a compact dimension sheet and confirm any ambiguous
interpretation. Use plain language. For example, “By the opening, I understand you mean the usable gap
inside the hook, measured vertically from its lower seat to the underside of the upper lip. Are those
the intended endpoints?” Identify the physical feature, direction and exact faces or points that define
the measurement.

Teach CAD and mechanical vocabulary gradually. On first use, lead with familiar wording and put the
formal term in parentheses, for example `usable inside space (internal clearance)` or
`distance between the two hole centers (center-to-center spacing)`. Give at most the short explanation
needed for the current decision, then reuse the same term consistently in later dimension sheets.
Correct terminology when it improves precision or learning. Do not derail the work for a harmless
everyday phrase. When terminology reveals a genuinely different geometric interpretation, explain both
interpretations and confirm the intended one before editing.

Use millimetres (`mm`) as the native unit for all dimensions, clearances, tolerances, layer heights, and
user-facing reports. When a source or specification uses inches, preserve the source value, show the
exact millimetre conversion where relevant, and verify the import or export scale before changing
geometry. Never present an unlabeled dimension.

Record the acceptable range alongside each controlling dimension. Include all relevant dimensions in
addition to the overall bounding box.

- units, measurement tool, stated precision, and whether a value is measured, estimated, or derived
- a physical coordinate convention and print orientation, with width/depth/height beside X/Y/Z
- overall outer X, Y, and Z of the real object, mating object, and designed part as applicable
- fit-relevant inner width, depth, height, bore diameter, recess, slot, and insertion depth at the
  locations that control assembly
- wall thickness, floor/roof thickness, lip overlap, tab or pin thickness, and minimum remaining
  material
- center-to-center spacing, edge offsets, insertion direction, motion envelope, and keep-out space where
  relevant
- intended fit class and behavior, such as loose/sliding, snug, press-fit, snap-fit, rotating,
  removable, permanent, sealed, or mechanically fastened

Before locking a close fit, close and zero the measuring tool, then repeat the controlling measurement
at more than one location or orientation when the object permits it. If a later check reveals a
consistent measurement offset, correct the measured inputs and recompute every dependent CAD dimension
from those inputs. Do not globally scale the part unless every decorative, structural, and interface
dimension is intentionally meant to scale together.

Show the endpoints or faces used for measurements in a labeled sketch or cross-section whenever words
alone leave room for reversal or inside/outside confusion. Explicitly distinguish overall outer size
from usable inner space and one-sided allowance from total diametral allowance. Derive a missing value
only when the geometry supports it. Show the equation, label it as derived, and do not silently treat it
as a measurement.

Keep four categories separate in the dimension sheet.

1. `Measured object` — the user's raw real-world measurement and uncertainty.
2. `Fit intent` — desired clearance, interference, overlap, or motion gap.
3. `Nominal CAD` — the modeled dimension after chosen allowances.
4. `Predicted as printed` — the expected result after known process effects.

When a missing or ambiguous value can materially change fit, strength, motion, or printability, pause
that geometry change and verify it with the user. Ask only for the unresolved measurements and explain
how to take each one with ordinary physical language.

## Process compensation and tolerance stack

Consider manufacturing effects before locking the nominal CAD dimensions. Record the printer and nozzle,
expected line width, layer height, wall count, material and brand when known, print orientation,
slicer/profile, and relevant prior fit evidence. With a calibrated printer and no evidence of a change
or slicer warning, start with zero dimensional bias. The engine defaults to zero as a modeling
assumption. Unknown calibration or bias remains an uncertainty. If other inputs are unknown, identify
which ones can materially affect the part and avoid pretending the predicted printed size is exact.

A fit calculation starts with measurement uncertainty, intended running clearance or interference,
printer dimensional bias (zero under the calibrated-printer assumption), material shrinkage or
expansion, orientation effects, surface roughness, elephant foot, hole undersizing, bridging or support
scarring, and any sanding, drilling, tapping, inserts, paint, glue, or other post-processing. Use
nominal and worst-reasonable cases when accumulated variation could make the difference between fitting
and failing.

Do not use one generic shrinkage percentage as a default. Shrinkage can be anisotropic and depends on
the material, brand, geometry, temperature, orientation, cooling, and profile. Prefer a relevant result
from an intended print, then verified compensation data in the exact slicer or filament profile, then
verified manufacturer data for the exact filament. Use a clearly labeled published material-range
estimate only when better evidence is unavailable. If no reliable value exists, state that uncertainty
explicitly. Confirm whether shrink compensation already exists in the slicer or filament profile so it
is not applied again in CAD.

Assign each allowance once, to CAD, the slicer or neither. The hole and pin calculation in
`p3d tolerance --help` uses the following sign convention. Set `s = +1` for an internal opening and
`s = −1` for an external pin. For allowances expressed in mm on the controlled dimension,
`CAD size = measured size + s × CAD allowances` and `slicer size change = s × slicer allowances`.
Positive allowances enlarge an opening and reduce a pin. The CLI assigns the supplied uncertainty and
clearance to CAD. Apply a measured process correction only where specified by `--process-bias-in`. Check
whether a slicer setting changes a diameter or offsets a contour on each side.

For a synthetic example, allow 0.20 mm total diametral clearance around a 10.00 mm shaft and reserve
0.05 mm for measurement uncertainty.

```sh
p3d tolerance --feature hole --measured 10.00 --uncertainty 0.05 --clearance 0.20
```

The nominal bore is 10.25 mm with no additional process correction. For concentric circles, the intended
0.20 mm diameter difference gives 0.10 mm radial clearance before the uncertainty allowance. Recalculate
for the actual material, process and duty.

Relate geometry to the deposition process.

- In X/Y, check walls, slots, pins, and gaps against nozzle diameter, actual line width, wall generator,
  perimeter count, and known hole or outer-dimension bias.
- In Z, check critical heights, ledges, floors, roofs, and clearances against layer-height increments
  and first-layer compression.
- Check that required wall, floor, and roof thicknesses produce the intended number of continuous
  extrusion lines or layers after slicing.
- Strength is directional. Print orientation, layer adhesion, seam placement, infill connection, and
  load direction can matter more than a small nominal dimension change.

Do not add a dedicated calibration or fit-coupon print by default. For a close fit, calculate and state
the allowance from the fit intent, known material behavior, profile compensation, deposition
constraints, and prior intended-print results. Learn from the completed part and carry its measured
outcome forward. If an interface-only test would materially reduce the risk or waste of a consequential
part, explain the tradeoff and obtain the user's approval before adding it.

## Preserve scope and source identity

Re-read and fingerprint the latest source before every regeneration. Keep the original and the last
successful version unchanged. When the user corrects a target surface or asks for a revert, restart from
the approved source and change only that feature.

When adapting an authorized reference shape, notch, plate or contour, use the exact supplied geometry. A
generic substitute, whole-object mirror, or broad projection can preserve the rough idea while damaging
artwork, asymmetric features, painting, or fit.

For topology-preserving mesh edits, identify the affected vertex or ring selection in physical
coordinates. Verify unchanged face connectivity, vertex count, protected surfaces, and the exact
displacement range.

Use `p3d edit-3mf --help` for bounded vertex movement within a selected archive member. Compare material
assignments and all unaffected instances as well as geometry. An unchanged file member establishes byte
preservation only. The edited shape can still change the final sliced paths and print outcome.

## Scaling and interface reconstruction

Classify every dimension as decorative, structural, or interface-critical before scaling.

- Scale decorative mass or silhouette as requested.
- Rebuild bores, adapter seats, twist tabs, keyed recesses, screw patterns, latch geometry, and
  clearances to explicit physical targets.
- Explain the fit stack. The receiving bore, inserted adapter body, recess, and retaining lip may
  require intentionally different diameters.
- After a large scale change, reassess walls, top/bottom layers, infill, supports, and heat exposure. A
  saved wall count does not scale with the object.

## Design for the sliced toolpath

Confirm that the slicer actually deposits the modeled features. Check the selected nozzle, line width,
layer height, and wall generator.

- Features near one extrusion line need a continuous layer-preview path. For a 0.6 mm nozzle, a 0.5 mm
  TPU ring may require Arachne and a deliberately narrower line width.
- Thin raised decoration needs enough root contact or a shallow backing web. Attractive empty space can
  create a brittle cantilever.
- A shallow underside engraving is often safer than a raised underside decoration for a part printed
  flat.
- Check minimum remaining wall for two-sided embossing or engraving.
- Manifold rings, tabs, and slotted adapters can still start as unsupported islands. Inspect the first
  supported layer and add support or redesign only if the print path requires it.
- Check each part's top-layer closure independently. Infill and perimeter count do not create a top
  skin.

Account for material behavior. TPU needs flex paths and printable thin walls. PLA is suitable for cool
decorative loads but can creep with heat. Load-bearing or safety-sensitive parts need material and
print-profile justification.

## Rigid multicolor interfaces

When converting separately assembled pieces into one rigid multicolor print, treat visible seam
placement and structural joining as different controls. Preserve the creator's visible perimeter,
crease, and surface texture. Place strength behind that boundary with a hidden backing flange,
tongue-and-pocket, socket, keyed underlap, or local bridge. Size the hidden feature against the selected
line width and layer height so it creates redundant continuous paths. Exact coplanarity and slivers
thinner than one line cannot establish a reliable joint.

Keep distinct color solids as parts of one multipart object when separate filament assignment matters. A
small controlled overlap may make the interface slicer-robust, but deeper arbitrary sinking can distort
the visible color boundary or create bleed-through. Verify the visible side in opaque solid views, the
hidden side in section views, bidirectional contact coverage numerically, and the exact layers where
both solids meet.

Do not use repair success as a substitute for structural proof. If a source-inherited non-manifold shell
prevents a Boolean connectivity result, either repair and validate an exported/rebuilt mesh or prove
continuous extrusion across the joint in the exact sliced toolpath. Label an unverified repaired
connection as inferred. Leave watertightness and physical continuity unconfirmed until independently
verified.

## Co-printed flexible liners in rigid bodies

Treat retention and grip as separate design problems when a flexible liner is co-printed inside a rigid
body, especially when the two polymers are known to bond poorly.

- **Retention.** Do not depend on inter-material adhesion. Capture the flexible solid with positive
  geometry such as a buried flange, undercut, end cap, keyed opening, or through-feature. Arrange the
  capture so service loads bear against the lock in compression or supported shear. Minimize loads that
  peel the flexible material away from the rigid body. Keep the materials as separate printable solids
  and verify that the capture is continuous in the sliced toolpath.
- **Grip.** Set contact pressure with the liner's compliant surface geometry. A physically immobile
  liner that still slips has passed the retention test. Changing the hidden lock or thickening the
  entire liner adds strain without addressing the demonstrated failure.

When more grip is needed after retention is proven, prefer a small number of broad, rounded local ribs
or contact lands over a uniform whole-bore constriction or sharp annular barb. Leave compliant relief
sectors between contacts, ramp the features smoothly along the insertion direction, and use a broad root
that is genuinely united with the liner. This raises local contact pressure while limiting insertion
shock, peel stress, and tear risk. Preserve the accepted liner everywhere outside the targeted contact
regions.

Check these features at three levels. Measure their radial or normal effect in the mesh, confirm
continuous extrusion paths and actual centerline displacement at the selected nozzle and line width, and
then record physical insertion, grip, liner movement, and any tearing. A successful print validates that
complete geometry/material/profile combination. Do not attribute success to one rib dimension without a
later controlled measurement.

## Decorative integration and surface changes

Choose the treatment that fits the decorative feature.

- native surface paint
- a separate multipart color insert
- a shallow engraving or negative part
- a raised relief formed into the receiving skin
- a single-material Boolean union

For a logo intended to look native, use the receiving part's actual panel boundary and surface. A
shallow height field or locally rebuilt skin is often more reliable than placing and repeatedly sinking
a separate emblem shell.

Check that an inlay follows the receiving contours and sits at the intended depth. Inspect the remaining
wall, the stroke width relative to extrusion width and the relief relative to layer height. Inspect
toolpaths on both sides. For text requiring complex shaping, verify the final vector outlines, reading
order and orientation.

Keep deliberate overflow local. If only ears and a tail should extend beyond a face, constrain the body
and other features inside and measure the intended overhangs.

## Functional designs and mechanisms

Trace both the load path and the motion path.

- Preserve fit-critical contacts while adding ribs, collars, backbones, or gussets along the force path.
- Prefer broad supported reactions and positive retention for vibrating machine mounts.
- Verify cable, PTFE, ventilation, lid, glass, and service clearances with the complete surrounding
  assembly.
- For a linkage, confirm input direction, output direction, stroke, lever ratio, flexure strain, and the
  actuator's full clearance tunnel. Inspect both rest and actuated states.
- Simplify when the actual load can rest on a flat lip or broad surface. Do not add tapered or coupled
  geometry without a physical need.

Identify the real contact that carries the payload before shaping a cradle around the surrounding
silhouette. Define a protected fit envelope through the complete insertion and seated path, and keep
decorative protrusions outside it. For a stepped cylindrical object, a smaller lower band may only need
to pass through a straight bore while the larger shoulder rests on a flat rim. In that case the rim is
the support and an internal wave, wedge, or taper should remain non-load-bearing unless physical
evidence proves otherwise.

## Physical-test loop

Use intended prints as the normal source of physical fit evidence. Do not schedule separate calibration
prints. A naturally occurring partial or failed print can still validate a locking interface or reveal
an unsupported island. If a small interface-only print is justified for safety or unusually high waste
avoidance, obtain approval first.

Treat measured print feedback as stronger evidence than a visual assumption. Record what fit, preserve
that geometry, and change only the remaining problem. Before a full functional print, use an appropriate
load, motion, or retention test and state its limits.

After a physically successful final print, record the accepted source and print-project hashes,
controlling measured inputs, nominal CAD dimensions, derived clearances, material/orientation, and what
the user actually confirmed. Carry the method forward while keeping dimensions specific to the tested
part. State when post-print caliper measurements or long-term load observations were not collected.

Record exactly which interfaces passed and which parts remain untested. Preserve the accepted revision
with its settings. Any new variant needs fresh checks, even when the original geometry fitted correctly.
