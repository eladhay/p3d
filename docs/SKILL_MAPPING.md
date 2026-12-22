# From the original workflows to p3d

Use this reference to find the command that replaced a script, identify which checks
it performs and decide what still needs independent evidence. The package contains
the operating guidance. No separate skill installation is required. See
[NOTICE.md](../NOTICE.md) for attribution and [Linux setup](REMOVE_MAC_DEPENDENCY.md)
for installation and acceptance checks.

A **port** adapts an existing implementation. A **rewrite** implements the workflow's
contract in new code. An **engine addition** turns a manual step into an explicit check
or adds a capability. **Excluded** means the operation or binary is absent from this
distribution. Source paths in the tables are relative to `p3d/` unless stated otherwise.

## local-3d-printing

| Original script or task | Command or module | Implementation and scope |
| --- | --- | --- |
| `mesh-report`, `mesh_report.py` | `p3d mesh-report` | NumPy rewrite for metrics, topology, volume, winding and bodies. No trimesh dependency in the core path. |
| `compare-meshes` | `p3d compare-meshes` | Rewrite comparing vertex displacement, bounds, extents, area, volume and indexed connectivity. Use `--require-same-topology` when connectivity must be preserved. |
| `mating-plane-report` | `p3d mating-plane` | Port of the mating algorithm onto NumPy meshes. Preserve the signed separation convention. |
| `three-mf-report` | `p3d three-mf-report` | Port with streaming member hashes and model counts. Large triangle lists need no full XML tree for the report. |
| `assembly-report` | `p3d assembly-report` | Port for inspecting assembly structure. Use `p3d assemble` for pose reconstruction. |
| `bambu-config-3mf` | `p3d config-3mf` | Port that creates a new configuration 3MF from a sliced 3MF. The destination must be new. |
| `bambu-gcode-report` | `p3d gcode-report` | Inspection in `gcode/evidence.py`. Reads embedded G-code, archive checksums, effective settings and optional slice results. |
| `bambu-layer-render` | `p3d layer-render` | Toolpath rendering from local G-code for selected or automatically chosen layers. |
| `bambu-approval-bundle` | `p3d approval-bundle` | Builds a local review bundle and manifest tied to an artifact hash. Review images never authorize submission. |
| `bambu-live-state` | `p3d live-state` | Offline interpretation of existing local files. Optional HMS catalog for health messages. No printer contact. |
| `bambu-cli` | `p3d bambu`, `p3d slice`, `tools/bambu_studio.py` | Linux rewrite using a native binary under Bubblewrap and Xvfb when headless, or a local container with networking disabled. Requires an isolated `--datadir`, refuses empty arguments and checks slice outputs. |
| `openscad-cli` | `p3d openscad`, `tools/openscad.py` | Linux rewrite with pinned native and Docker routes. The container uses CPU-specific digests, no network, a read-only root and the workspace mount. Check exit 2 for confinement or platform errors and 127 for missing tools. |
| `macos-graphics-cli` | `p3d views` | Platform-specific launcher excluded. The engine renders orthographic and isometric inspection views. |
| Studio GUI project setup | `p3d build-3mf`, `threemf/project_builder.py` | Engine addition for plate layout, orientation, filament slots and process settings. Follows the Studio 02.08.02.61 layout. See [Build a project](BUILD_3MF.md). |
| `prusa-cli` | `p3d prusa` | Secondary slicer with a separate data directory. Its output is for comparison only. |
| `cadquery-cli` | `p3d cadquery` | Runs a trusted script with the automation interpreter and task-local caches. |
| `pymeshlab-report` | `p3d pymeshlab` | Port of the independent, non-repairing topology report. These three secondary runners do not inherit the native Studio sandbox. |
| `tool-report` | `p3d tool-report` | Checks libraries, executables, pinned installs, image availability and sandbox operation. Can run local version, import, Docker inspection and isolation probes. |
| `setup-analysis-runtime`, `setup-automation-runtime` | [Installation](../CONTRIBUTING.md), [optional dependencies](OPTIONAL_DEPENDENCIES.md), [configuration](../config.example.toml) | Machine-specific installers excluded. Use Python environments and explicit tool paths. |
| Pinned tool installs | `p3d setup openscad`, `p3d setup bambu-studio`, `tools/install.py`, `tools/sandbox.py` | Fresh AppImage installs verify SHA-256 before executing the extractor without FUSE. Later native calls isolate networking, home and temporary files, mount tools read-only and allow workspace writes. Installation requires a trusted source. |
| Task workspace | `p3d init` | Creates separate `work/` and `outputs/` directories. Preserve original inputs and choose fresh paths. |
| Assembly diagnostics | `p3d assemble`, `p3d params` | Inspect solver parameters, assembly graph and diagnostic poses. A rejected pose stays rejected when rendered for diagnosis. |
| Surface and layer checks | `p3d bed-contact`, `p3d layers`, `p3d toolpath` | Separate downward contact facets, geometric layer estimates and G-code feature statistics. |
| Learned defaults and references | `p3d rules`, `knowledge/data/` | Use `--topic`, `--ladder`, `--list-docs` and `--doc` to inspect the 26 defaults, seven levels and public engineering guides. |
| `component-inventory.md` | `p3d inventory`, `inventory/store.py` | Empty by default. A separate fictional example supports receiving, measuring, checking a bill of materials, reserving and consuming stock. Keep actual records outside the checkout and select them locally with `--file`. |
| Tolerance stack | `p3d tolerance` | Engine addition for measurement, uncertainty, clearance and process bias. Bias starts at zero. Apply compensation once in CAD or the slicer. |
| Preserve metadata during mesh-only edits | `p3d edit-3mf` | Moves selected vertices in one specified member. Checks that other members and protected metadata remain byte-identical. |
| Assisted task workflow | `p3d agent`, `agent/engine.py` | Optional Anthropic tool loop. The system prompt uses the two approved public guides. References are allowlisted and hash-checked, inventory stays empty and no printer tool is available. Read `p3d rules --doc agent-privacy.md` before considering external requests. |

## Verification ladder

`p3d verify` implements the seven levels in `verify/ladder.py`. The output directory
contains `ladder.json`. Treat an incomplete checkpoint as evidence of work in progress.
A zero command exit alone cannot close partial checks or reviews that need judgment.

1. **Freshness.** Record the actual input and SHA-256. Supply `--expect-sha256` when
   checking a specific revision. A changed artifact needs new evidence.
2. **Dimensions.** Check the supplied `--contract`. Overall bounds alone leave walls,
   sockets, clearances and internal features unverified. The automatic contract checks
   cover axis extents, minimum Z and volume. Keep measured, derived, nominal CAD and
   predicted printed dimensions distinct.
3. **Topology.** Check watertightness, winding, positive volume, degenerate and duplicate
   faces. Disconnected bodies inside a part need confirmation. Use `--expect-bodies`
   for the intended total. With `--before`, defect counts distinguish inherited defects
   from increases after editing. `--corroborate` requests an independent PyMeshLab report.
4. **Change and preservation.** Compare meshes and 3MF members against `--before`.
   Check ZIP integrity. Use `--require-same-topology` and `--require-same-members`
   where applicable. Protected `Metadata/` changes fail unless explicitly permitted
   per existing member with `--allow-metadata-change`. Added or removed protected
   members remain failures.
5. **Fit and views.** Inspect the seven rendered directions and actual interfaces.
   Use numerical proximity, mating planes or sections to support a fit claim. Rendered views
   require human review. Suppressing renders leaves a gap.
6. **Layer behavior.** Inspect bed contact, first layers, overhangs and floating
   islands. Without G-code, mid-air starts and excessive overhangs with support
   disabled can fail this level. When support is enabled, check the actual sliced
   layers. Use `--gcode` and `--control-gcode` for toolpath and complexity comparisons.
7. **Native application.** `--slice-project` invokes Studio's `--info` and isolated
   slice. Check the process, `result.json` with `return_code` zero and `error_string`
   equal to `Success.`, and exactly one produced `.gcode.3mf` for that verification
   pass. Inspect its CONFIG_BLOCK with `--expect-settings`, archive integrity, tool
   use and rendered critical layers. Review warnings, active filaments, purge and
   color changes, primary and auxiliary time and mass. This level never auto-passes.

## bambu-safe-print

`p3d preflight` writes a schema-3 record through `preflight/record.py`. Its verdict is
always **PREFLIGHT ONLY — UI-FREE SUBMISSION UNAVAILABLE**. It refuses credential-like
fields and records unresolved gaps. Separate the following checks when reviewing it.

- Match the exact artifact hash to the verification ladder, native slice outputs and
  approval-bundle manifest. Review incomplete levels and warnings. Check the tool
  sequence, time, mass and per-filament use from the matching slice results.
- Preserve the original request, printer and plate profile, plate index, orientation
  and nozzle assumptions. Require one source per logical filament and coverage of
  every tool the G-code uses. Record any component bill of materials separately.
- For locally supplied state evidence, check the schema-1 read-only receipt, capture
  JSON file count and digest. Both receipt and device time must be no more than ten
  minutes old and never in the future. Check timestamp regressions, temperatures,
  material routes and trays, health messages and a known idle state (`IDLE` or
  `FINISH`). Offline interpretation cannot produce a fresh device capture.
- Record physical confirmations separately. A package cannot establish bed
  clearance, material routing, a successful start or a first-layer observation.

`p3d legacy-preflight-guard` retains the historical schema-v2 validator from
`preflight_guard.py`. Its camera evidence is unavailable here. The deprecated
`--mode submit` remains blocked even for a complete-looking packet.

### Excluded printer operations

The former `bambu-readonly-capture`, `bambu-printer-light`, `bambu-printer-light-test`,
their probes and manifest or receipt helpers are excluded. The compatibility checks
in `live/gates.py` preserve exact, per-call human approval semantics. They cannot
enable transport. Monitoring parameters do not establish production evidence.

For migration audits these former entry points have **no operational equivalent**.

| Excluded task | Original names |
| --- | --- |
| Camera and first-layer evidence | `bambu-camera-frame`, `bambu-camera-manifest`, `bambu-camera-verify-first-layer` |
| Nozzle mapping and attestation | `bambu-nozzle-mapping-request`, `bambu-nozzle-mapping-response`, `bambu_extract_studio_attestation.py` |
| Manifest creation and printer commands | `bambu-print-manifest suggest`, `bambu-print-manifest build`, `bambu-print-submit`, `bambu-print-control-submit` |
| Start checks and recovery | `bambu-print-verify-start`, `bambu-print-reconcile-unknown`, `bambu-print-recover-receipt` |

Camera helpers and the submission probe are excluded. A reconstructed session or copied application
metadata cannot establish authorization. `p3d live capabilities` lists the boundary.
All other `p3d live` actions and `p3d print` refuse with exit 69.

## Engine additions and regression evidence

The table describes reproducible checks and limits. No private project, image, device
capture or external agent session is needed. The [assembly example](ASSEMBLY_EXAMPLE.md)
and [solver guide](ASSEMBLY.md) give a starting point for testing.

| Capability | Implementation | Reproducible checks and limits |
| --- | --- | --- |
| Streaming mesh reader | `threemf/fastmesh.py` | 3MF and XML-layout fixtures exercise components and transforms. Profile large models separately before setting resource budgets. |
| Bambu project model | `threemf/bambu_project.py` | Inspect volumes, plates, source offsets, build instances and filament slots. Check repeated objects and transforms. |
| Saved assemblies and rigid groups | `assembly/saved.py`, `assembly/rigid.py`, `assembly/grouped.py`, `mesh/sdf.py`, `mesh/distance.py` | Synthetic checks cover shared and separate frames, symmetry, rotated connectors, contact versus overlap and socket relief. |
| Cut connectors and parked pieces | `assembly/cut_connectors.py`, `_buried`, `seat_connectors`, `_compound_holes`, `ExactField` | Re-register a cut piece shifted and rotated by 8 degrees, seat two dowels across the cut, account for negative cutters and leave incompatible pairs unresolved. |
| Loose parts | `assembly/recess.py`, `loose_groups`, `find_recesses`, `seat_along_axis`, `orient_into_recess` | Check a blind hole tilted 25 degrees and 3 mm deep, reject occupied recesses, turn and seat a sideways peg. |
| Pose search and assembly pipeline | `assembly/solver.py`, `assembly/pipeline.py`, `assembly/graph.py` | Synthetic socket, connection and graph tests. Inspect disconnected parts, ambiguous attachments, collision depth and rejected diagnostic poses. |
| Assembled preview | `threemf/assembled_writer.py` | Re-read one multipart object, check transforms and preserved mesh bytes. Verify actual layout, nozzle reach, excluded bed regions and tower interference separately. |
| Containment and penetration | `mesh/inside.py` | Ray parity, deep intersections and batching checks. Contact and overlap are independent. |
| Plane sections | `mesh/section.py` | Tests include sections through vertices and edges, tangencies and invalid normals. |
| Geometric layers | `slicing/layers.py`, `p3d layers` | Synthetic first-layer area, thin walls and floating islands. Compare critical cases with the actual slicer. |
| Studio container | `docker/bambu-studio/` at repository root, `tools/bambu_studio.py` | Command construction, datadir, local image and offline runtime checks. The separate CLI smoke test checks startup only. |
| Project builder | `threemf/project_builder.py`, `p3d build-3mf` | Layout, plate origins, orientation, settings and height refusals, reach and tower warnings, template extraction and vertex round-trip. A separate Studio comparison is required. |

## What to verify independently

Run the [clean Linux suite](../CONTRIBUTING.md#linux-checks). It includes synthetic
STL, OBJ, 3MF, GLB and glTF inputs, topology and mating signs, targeted edits and
metadata checks, G-code checksum tampering and settings, toolpath statistics,
layer rendering, measurement contracts, tolerance stacks and checkpoint handling.
It also covers fresh approval checks, blocked operations, credential rejection,
inventory transitions, fake-client tool calls, path confinement, no-overwrite
behavior, document access and package privacy. AppImage tests use a stand-in
executable. The required Linux isolation check exercises real Bubblewrap.

1. Compare an engine-built project to the same job prepared in Studio. Check
   plate placement, per-part filament, settings, layer count, predicted time and
   grams. Compare native and container slices using the same inputs. Review the
   actual package, its approval bundle and reconstructed preview in Studio.
2. Test the selected OpenSCAD runtime with the real export settings. Exercise
   `p3d config-3mf` on your own sliced package and validate the resulting settings.
3. Check numeric parity on representative meshes. The native report considers a
   mesh watertight when every edge is shared by exactly two faces. Inspect winding, volume,
   Euler number and edge-connected bodies. Duplicate and degenerate faces are
   counted after coincident vertices merge. A raw STL read with `process=False`
   in trimesh can give different counts. The centroid is area-weighted. Review
   boundary and non-manifold edges and vertex-connected bodies separately.
4. Check units for GLB and glTF. The reader uses coordinates as stored. Convert
   unsupported inputs such as STEP with a suitable independent tool. For tight
   fits, compare the voxel field with triangle surfaces and inspect the insertion
   path. See the [regression plan](ROADMAP.md).
5. Treat optional dependencies, external API behavior and physical outcomes as
   separate evidence. A scripted client proves the local loop only. No printer
   integration is available for revalidation in this distribution.
