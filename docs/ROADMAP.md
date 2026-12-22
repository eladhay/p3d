# Assembly limits and regression plan

This backlog records open engineering questions and the checks needed to resolve
them. Use generated shapes or fixtures with explicit redistribution rights. Keep
private designs, photographs, logs and machine information out of test cases.

## Verify the reference before scoring a solver

A saved pose may be a print layout, an exploded view or a partly assembled model.
Keep the original geometry, transforms, scale, paint and settings fixed. Test
the reference for complete membership, connected contacts and deep overlaps
before removing the placement hints. Track a missing part, an unsupported
format and an ambiguous reference separately. A reference that needs repair
cannot establish an untouched target pose.

[Saved-pose tests](../tests/test_release_references.py) generate a seated
insert, a gap and an overlap, then carve out a socket without moving the
insert. They check connectivity and material overlap separately, including
negative volumes. Extend these controls to coincident solids, a misplaced
cutter and two imports that intersect after their offsets are applied. Include a valid split-file
project and an unreadable member reference. Compare the source and exported
geometry independently. Record any deliberately unresolved parts.

## Distinguish real errors from equivalent assemblies

A symmetric dowel may turn end for end or two identical inserts may exchange
places while producing the same assembly. Compare physical occupancy and
interfaces as well as per-part poses. Move an asymmetric part to a different
socket as a negative control. A mirrored colour layout can share the same
centroid distances as the original. Two distinct surfaces can also have the
same area, centroid and second moments.

Design a comparison that preserves handedness, surface detail, material and
paint under rigid motion and retessellation. Include mirror pairs, repeated
lobes with different colours and equivalent baked and component transforms.
Measure memory on many-volume parts. The current all-pairs distance key grows
quadratically. A replacement should use space proportional to volume count.

## Test joint selection under ambiguity

A wrong pin placement can move every part suspended from it. Review warnings
that name those dependent parts. A second, independent path to a root should
remove them from that warning. The warning leaves placement, ranking and
acceptance unchanged. [Synthetic graph tests](../tests/test_release_attachments.py)
cover these cases.

The current field samples voxel centres but its lookup can be offset by half
a voxel along each axis. That matters near a surface. A thin wall can also
overlap a pin by volume even when surface samples look acceptable. Check both
directions of overlap for a proposed joint before choosing it and again in the
final audit. Test a near-symmetric socket with several valid spins and a
fixture where the largest part was tilted for printing.

Before changing distance fields, cache keys, search ordering or thresholds,
run the same generated fixtures with and without saved hints. Include a round
pin with a suspended load, an internal dowel, a tool with a keyed handle,
a rotated blind recess and competing near-symmetric flat cuts. Check the sign
and magnitude of distances on both sides of a known plane at several grid
offsets. Compare cold and warm caches, validate collisions independently and
flag silently accepted mistakes separately from unresolved placements.
Report both the number of evaluated joints and the number of complete models
on a fixed set of eligible references.

## Bound resource use and preserve failure evidence

Exercise two workloads independently. Dense meshes stress feature extraction,
distance fields and cut-face matching. Repeated low-polygon pieces can produce
many candidate joints and an expensive tree search. Use a fixed comparison
budget such as 2 CPUs, 4 GiB and 1,800 seconds per case at normal effort.
Record each stage, peak memory, candidate counts and the last checkpoint.
An interrupted or exhausted run is incomplete. It provides no acceptance
verdict. Recheck a small control between runs.

Check that saved offsets from different kit plates cannot anchor the graph
when the corresponding solids overlap. Include a fixture with matching cut
faces competing against a weaker attachment. Track grouping, internal overlap,
export, independent verification and slicing separately. A connected graph can contain collisions. A file can exist
after a failed slicer run. Preserve exit status, the parsed result and specific
diagnostics as distinct observations. Use a synthetic conflicting result to
test that a generated file alone cannot establish success.

## Keep hardware validation separate

Hardware control is outside this distribution. Before considering a live
integration, test a simulated acknowledgement stream with stale, reordered,
duplicate and wrong-device replies. Require exact parsed request identifiers,
the selected device and a reply after the request. A substring match cannot
establish any of these. Keep raw captures private. Reject unknown state and
invalid timestamps in any evidence used for preflight. Physical validation
would require a separate, explicitly approved operation.
