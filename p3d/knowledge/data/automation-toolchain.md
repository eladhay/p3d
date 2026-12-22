# Isolated automation toolchain

Use these tools only when their independent evidence or modeling capability materially helps. Keep optional tools in isolated environments without modifying shell profiles or system Python packages. Run `p3d tool-report` to inventory configured runtimes. Record versions and digests separately from project evidence. Installation and image acquisition can require a network connection.

The engine targets Linux. Check architecture and binary availability separately for each runtime. For native OpenSCAD and Bambu Studio, verify that Bubblewrap isolation works before use. The normal sandbox isolates networking, hides the home directory and uses private temporary storage, read-only system mounts and explicit writable paths. Keep confidential content outside the workspace. Optional secondary tools use their own processes. A task-local cache or data directory alone cannot isolate a script. Use only trusted code and inputs.

## OpenSCAD

Run `p3d openscad ...`. In automatic mode the engine prefers a pinned native installation, then Docker when configured, then a native binary. Check what was actually selected. In container mode the default configuration pins an official image digest per architecture, disables container networking, uses a read-only root with a temporary cache and mounts the explicit workspace read-write. Keep the current directory and all input and output paths under that root. Stage dependencies under the task’s `work/` directory or set `OPENSCAD_WORKSPACE_ROOT` to a dedicated containing directory.

When qualifying a runtime, test ECHO, AST, CSG, customizer `-p` and `-P`, repeated `-D`, relative `include` and `use`, imported STL, spaces in paths, Manifold STL and 3MF export, binary STL, JSON summaries, text and font geometry, and seven offscreen PNG views. Verify clean negative exits for syntax errors, hard warnings, missing inputs and empty geometry. Use `--hardwarnings` when warnings should fail the check. Use an exact digest instead of a moving image tag. Recheck geometry after export.

## PrusaSlicer

Run `p3d prusa --dir <task-work-dir> ...`. Always use a task-local data directory.

- Use it as a secondary slicer for exported STL/OBJ geometry: compare layer survival, support classification, first layers, and G-code path structure against Bambu Studio.
- Keep secondary G-code separate. Never use Prusa-generated G-code on a Bambu printer.
- Do not open and resave the authoritative Bambu 3MF with PrusaSlicer. It does not prove Bambu-specific profiles or preserve all Bambu metadata.
- Bambu Studio and PrusaSlicer share ancestry, so agreement is corroboration rather than full implementation independence.

## CadQuery

Run Python scripts with `p3d cadquery --dir <task-work-dir> <script.py> [args...]`, which uses the configured interpreter and task-local caches.

- Prefer OpenSCAD for established parameterized source and straightforward constructive geometry.
- Choose CadQuery for a new component when an OpenCascade B-rep materially improves fillets, lofts, shells, mating-face queries, STEP exchange, or assembly reasoning.
- Keep the source script, export STEP as the B-rep control when useful, and export STL/3MF for mesh/slicer checks. Apply the same measurement, topology, fit, visual, and native-slice gates used for OpenSCAD.
- Do not translate a working OpenSCAD model merely to standardize tools.

## PyMeshLab

Run `p3d pymeshlab <mesh> [--require-closed] [--require-two-manifold] [--require-positive-volume]`.

- Use it as an independent, non-repairing topology report when `mesh-report`, OpenSCAD, a Boolean engine, or a slicer disagrees.
- Compare source hash, bounds, component count, boundary and non-manifold edges, degenerates, duplicate faces, winding consistency, and signed volume.
- A disagreement keeps the topology gate open. Localize the implicated edges/faces before deciding whether the source, tessellation, checker assumption, or file orientation explains it.
- Never run an automatic MeshLab repair filter from this wrapper. Diagnose first and make any repair explicit and reviewable.

## Runtime maintenance

Useful version baselines for comparison are OpenSCAD 2026.01.19, PrusaSlicer 2.9.6, CadQuery 2.6.1 with cadquery-ocp 7.8.1.1.post1, and PyMeshLab 2025.7.post1. Verify the actual versions available for your architecture. The optional Python extras do not pin these versions. In an isolated environment, install them from a reviewed checkout with `python -m pip install ".[corroborate,cad]"`. For PrusaSlicer, verify an official Linux AppImage against its published SHA-256, extract it and set `prusaslicer_bin`. Run `p3d tool-report` after any container, Python-runtime or package change.

Require native-architecture and functional smoke tests before relying on optional assets. Validate offscreen rendering with the selected runtime. Requalify the full command matrix before changing the pinned OpenSCAD digest. Record missing tools and unresolved disagreements as gaps. Package installation alone cannot establish that a workflow works.
