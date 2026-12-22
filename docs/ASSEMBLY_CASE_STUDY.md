# Case study · when an insert appears to fit

A saved project can line its parts up for inspection. A reconstruction can
then align two flat faces with a tiny residual while burying the insert in
the housing. This case separates those two errors. Every numerical example
below comes from the [generated reference tests](../tests/test_release_references.py).
No downloaded project is needed.

## Run the examples

In a source checkout with the core dependencies installed, run:

```sh
python -m unittest -v tests.test_release_references tests.test_release_attachments
python -m unittest -v tests.test_recess_seating.LooseSeatingTests
python docs/images/make_readme_images.py --output work/demo
```

The reference tests read saved transforms without adjusting them. The seating
test and [disc and peg walkthrough](ASSEMBLY_EXAMPLE.md) exercise placement
search. Report these results separately. An accurate saved pose and the ability
to discover a pose from loose parts are different capabilities.

## Recover the right coordinate frame

1. Compare the build plate, saved assembly and component transforms. Keep each
   object's scale, handedness and part membership. A display row, repeated
   identity transforms or independently centred meshes can yield an
   implausible assembly despite a perfectly valid project file.
2. Test the recorded source offsets as a hypothesis. When a volume has also
   been rotated, compare the reconstructed mesh plus offset with the
   corresponding rotated hypothesis. Score surface contact, gaps and overlap
   in the same frame. Avoid counting a plate rotation twice.
3. Look for an outlier near the origin. A child attached to that misplaced
   part can appear to float even when its own transform is correct. Correct
   the parent first and carry the dependent subassembly with it.
4. Check the total occupied envelope against a known dimension, then inspect
   the important interfaces individually. A plausible overall height cannot
   establish that every attachment is correct.

## A controlled collision

The host spans X 20–30 mm, Y 15–25 mm and Z 0–10 mm. The insert spans
X 23–27 mm and Y 18–22 mm and is 4 mm tall. Its volume is 64 mm³.
The test varies the insert's bottom Z and whether the host has a negative
volume acting as a cutter. Component and assembly origins differ.

| Bottom Z | Host | Connected components | Fraction of insert inside host material |
| ---: | --- | ---: | ---: |
| 15 mm | Solid | 2 | 0 |
| 10 mm | Solid | 1 | 0 |
| 6 mm | Solid | 1 | 1 |
| 6 mm | Matching socket | 1 | 0 |

A 5 mm air gap produces no collision but leaves two components. A buried
insert produces one component. Only a second check reveals that all 64 mm³
of the insert occupy material. Cutting the socket changes that fraction to
zero without moving the insert. These are geometric controls with idealized
dimensions. A real joint requires manufacturing clearance and a usable
insertion path.

## Why a small registration residual can mislead

Point-to-plane iterative closest point (ICP) measures error along the
target normal. Moving sideways across a flat patch can leave that error
almost unchanged. A good score can coexist with a covered socket, an
exposed rim or a deep collision elsewhere.

Inspect sections across the opening at several depths. When a second piece
shares the top of a socket, compare both footprints with the free surface.
Count deep interpenetration first, then contact area and the number of
previously floating parts that acquire support. Compare a second placement
independently. Report translation, rotation, remaining play and the effect on
every attached child. Repeated pegs can preserve contact while moving an
asymmetric child to the wrong side.

The [attachment tests](../tests/test_release_attachments.py) remove one
selected edge and identify all pieces that lose their last path to a root.
Adding another root or a second path changes the affected set. This gives a
reviewer a way to prioritize a weak joint without changing its score.

## Confirm the preview and the plate separately

- Count expected volumes, connected components and remaining free parts.
  Identify open meshes before trusting an inside test. Report the worst
  penetration depth and affected surface fraction. Preserve open meshes
  until a repair is explicitly requested.
- Reopen the exported preview. Inspect transformed vertices, colors,
  component identities and settings. Where a transform-only edit should
  preserve a member, compare its hash. Identify removed or stale slice
  records and thumbnails. Inspect opaque views from several directions.
- Use the original plate layout for layer analysis. Compare continuous
  bed-contact area and per-part first layers against a fresh native slice.
  A disagreeing part remains unresolved even when the majority agree.
  Check units, scale, plate assignment, Z offset and the selected process
  before attributing a discrepancy to the tool.

For a larger project, stream large XML members, measure distance to the
surface instead of to a triangle centre, separate contact tolerance from
deep penetration and check that the renderer does not hide near surfaces.
See [the assembly method](ASSEMBLY.md) for the implementation and
[the regression plan](ROADMAP.md) for remaining limitations.
