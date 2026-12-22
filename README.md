# p3d

Inspect meshes, prepare Bambu Studio 3MF projects and reconstruct assemblies locally on Linux.
The core commands run without an AI account, a printer connection or a hosted service.

| Saved positions | Reconstructed assembly |
| --- | --- |
| ![Domed peg lying beside a disc](docs/images/assemble-before.png) | ![Peg seated in the disc](docs/images/assemble-after.png) |

The [reproducible example](docs/ASSEMBLY_EXAMPLE.md) uses two generated parts. The engine reads
a saved layout, searches for a matching recess and checks how the parts meet. Review the original
model and placement report before relying on a preview. A pose can fit geometrically while leaving
the intended orientation, fastening method or physical tolerance uncertain.

## Try it from a source checkout

Use CPython 3.11 or 3.12 and a fresh virtual environment. The first install downloads the Python
build tools and dependencies. For an installation with pinned hashes see [CONTRIBUTING](CONTRIBUTING.md).

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
p3d tool-report
p3d live capabilities
p3d inventory list
p3d inventory list --file p3d/inventory/example.json
python docs/images/make_readme_images.py --output work/demo
```

The default inventory is empty. The example contains fictional components. Keep a separate inventory
outside the source checkout and pass its path with `--file`. The demo writes two PNGs under
`work/demo/` and uses a temporary project.

## Work on your own copy

Use a dedicated workspace for each project. Choose new output paths and keep the input unchanged.
For a Bambu Studio project named `input.3mf`, start with these commands.

```sh
p3d three-mf-report input.3mf
p3d assemble input.3mf --out work/assembly --effort fast
```

Check the report for missing parts, deep overlaps, ambiguous placements and weak contacts.
Keep uncertain results for review. A reconstructed preview does not establish a usable print layout.
The [assembly guide](docs/ASSEMBLY.md) covers solver settings, checkpoints and diagnostic exports.
The [regression plan](docs/ROADMAP.md) tracks unsupported or ambiguous cases.

To prepare a new plate, supply your own meshes and machine settings in a [build job](docs/BUILD_3MF.md).
Use `p3d build-3mf` for placement and `p3d verify` for project checks. Slicing requires a separate
Linux Bambu Studio installation or a locally built image. OpenSCAD is optional. See
[configuration](config.example.toml) and `p3d rules --doc automation-toolchain.md` before installing tools.
Native tool runs require working Bubblewrap isolation by default. Use trusted tools and files
in a dedicated environment, with access limited to the project. Keep secrets out of the environment.

## Privacy and boundaries

- `p3d live-state` can interpret an existing local capture. This distribution has no printer transport.
  Requests for live reads, lights, camera, nozzle mapping, submission or control exit with code 69.
  Preflight reports cannot authorize a print. Physical fit and print results require separate checks.
- The optional agent sends the task and tool results to an external provider. Read
  `p3d rules --doc agent-privacy.md` before enabling it. Limit it to a workspace whose contents
  you may disclose. No agent is required to follow this guide.
- Use synthetic reproductions for [contributions](CONTRIBUTING.md). Follow the [private reporting
  guidance](SECURITY.md) for sensitive findings.

## Known measurement limit

The voxel distance field can report a nonzero distance at a surface. On the generated
12 mm cube, the face centres read up to 0.25 mm away from the true surface at 0.5 mm
spacing and 2 mm padding. Grid alignment affects the error. Confirm close fits against
the triangle surfaces and check the full insertion path. Reproduce the comparison with
`python -m unittest tests.test_surface_reference`.

## License

p3d is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE.md](NOTICE.md) for attribution and third-party software notices.
