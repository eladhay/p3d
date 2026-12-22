# Moving an offline p3d workflow from macOS to Linux

The target is a single Linux machine for project preparation, geometry analysis and
offline slicing. The engine runs on Linux without a Mac. A previously accepted export
or slice is useful for comparison even after the original desktop is gone. Keep the
previous workflow available until the checks you depend on pass.

Use a dedicated environment. Ubuntu 24.04 is the CI target. Core dependency locks cover
x86-64 and arm64. The Studio container below targets **Linux amd64**. Check native tool
availability separately for the selected CPU. Times below are planning estimates for
an existing Linux installation. Downloads, full test runs and large slices can take longer.

| Capability | Desktop workflow | Linux implementation | Acceptance evidence |
| --- | --- | --- | --- |
| Print project | Studio GUI for orientation, plates, placement, slots and settings | [p3d build-3mf](BUILD_3MF.md) | Engine round-trip, followed by an independent Studio slice |
| Mesh, 3MF and G-code reports, verification, assembly, layer geometry | Python tools | Core p3d commands | Synthetic suite plus comparisons on your own inputs |
| OpenSCAD | Separate container runtime | Pinned AppImage in Bubblewrap or digest-pinned Docker image | Version and exported mesh comparison |
| Bambu Studio | Desktop slicer | Pinned AppImage with Xvfb or a locally built image | CLI startup, slice result, toolpaths and effective settings |
| PrusaSlicer, CadQuery, PyMeshLab | Separate runtimes | Optional Linux binaries or wheels | Verify each tool you use independently |
| Printer state and lights | Device-specific integration | Only existing local state files can be interpreted | Live operations unavailable |
| Camera, nozzle mapping, submission and control | Outside offline preparation | Unavailable | Calls must remain blocked |

The portability regression in `tests/test_ladder_and_safety.py` checks the package,
example configuration and container recipes for platform-specific dependencies.
See the [tool mapping and coverage limits](SKILL_MAPPING.md) for details.

## Phase 1 — install the engine (about 15 minutes)

Start with a clean checkout. These examples use a new shell, a new virtual environment
and fresh output paths. Use an ordinary user for everything except OS package installation.

```sh
sudo apt-get update
sudo apt-get install -y python3 python3-venv git bubblewrap xvfb xauth
git clone https://github.com/eladhay/p3d.git
cd p3d
python3 -m venv .venv
. .venv/bin/activate
python -I tools/release_check.py
version=$(python -c 'import sys; print("%d%d" % sys.version_info[:2])')
python -m pip --isolated install --no-cache-dir --only-binary=:all: --require-hashes -r "constraints/ci-$version.txt"
python -m build --no-isolation
python -I tools/release_check.py dist/*.whl dist/*.tar.gz
python -m pip install --no-index --no-deps dist/*.whl
python -m pip check
python -m unittest discover -s tests -t . -v
p3d tool-report
p3d inventory list
```

Use CPython 3.11 or 3.12 with these locks. Check for test failures and skips.
`required_core_ok` must be true and the default inventory empty. The ordinary
suite can skip isolation on an unsuitable host. Phase 2 makes that check mandatory.
For repeatable builds, see [Contributing](../CONTRIBUTING.md).

Set a dedicated workspace outside the source tree. For a temporary configuration
in this shell, use a new directory that contains only this task.

```sh
export P3D_WORKSPACE_ROOT="$(mktemp -d)"
p3d init "$P3D_WORKSPACE_ROOT"
```

For persistent use, choose a private project directory instead. Copy selected keys
from [config.example.toml](../config.example.toml) into `~/.config/p3d/config.toml`
or a file named by `P3D_CONFIG`. Set `workspace_root` to that project directory.
Environment overrides take precedence. Keep tool installs, personal inventories,
credentials, saved sessions and unrelated projects out of the writable workspace.

## Phase 2 — verify isolation and OpenSCAD (about 15 minutes)

From the checkout, run the mandatory check before testing any native tool.

```sh
python -m tools.check_isolation
p3d tool-report
cd "$P3D_WORKSPACE_ROOT"
```

Require a successful real test and `sandbox.working` equal to `true`. The test checks a
host listener, a home-directory marker and an attempted write outside the workspace.
With `sandbox = "auto"` or `"bwrap"`, native Studio and OpenSCAD use an isolated network,
a hidden home, a private temporary directory and read-only system mounts. The workspace
is writable. The process can still see inherited environment variables and some host
files. Use a clean environment with no secrets.

If the check fails, inspect the sandbox diagnostic, the installed binary, namespace
support and the host policy. On Ubuntu 24.04, AppArmor restrictions are one possible
cause. The [test workflow](https://github.com/eladhay/p3d/blob/main/.github/workflows/tests.yml) shows the exception scoped
to the system Bubblewrap executable on a disposable runner. Keep host-wide protections
in place. Have the administrator review any local exception and rerun both checks.
A disabled sandbox cannot satisfy this phase.

### Install a pinned OpenSCAD build

Obtain a compatible Linux AppImage from [OpenSCAD](https://openscad.org/downloads.html).
The container pins in `p3d/config.py` target 2026.01.19. Match the reference version
when comparing exports. In the example below, set `OPENSCAD_FILE` to the downloaded
file, `OPENSCAD_VERSION` to its release and `OPENSCAD_SHA256` to the independently
verified digest. Stop if the publisher, provenance or digest is uncertain.

```sh
sha256sum "$OPENSCAD_FILE"
p3d setup openscad --file "$OPENSCAD_FILE" --sha256 "$OPENSCAD_SHA256" --version "$OPENSCAD_VERSION"
p3d openscad --version
p3d tool-report
```

For either supported AppImage, `p3d setup` accepts one of `--file` or an official HTTPS
`--url`. A fresh installation checks SHA-256 before running the image's own extractor
without FUSE. **Extraction executes code outside the run sandbox.** A hash of a download
by itself cannot establish who supplied it. The installer records the version, source,
digest and executable under `tools_dir`. It may reuse an executable at an existing install
path. For an independent check, start with a clean, trusted tools directory.

Confirm the selected mode, pinned installation and version. Export the same trusted
design with identical parameters in both environments. Put the earlier export in
`reference.stl` and the design in `part.scad`.

```sh
p3d openscad -o work/linux.stl part.scad
p3d compare-meshes reference.stl work/linux.stl --require-same-topology
```

The topology flag checks vertex shape and indexed face connectivity. Also compare
vertex displacements, bounds, volume and area. Investigate differences before accepting
parity. For container mode, install Docker Engine and select `openscad_mode = "container"`.
The runner selects a digest by CPU, mounts the workspace and runs with a read-only root
and networking disabled. Image retrieval may require a network connection. In automatic
mode, the engine prefers a pinned native install, then Docker when available.

## Phase 3 — qualify Bambu Studio slicing (allow about an hour)

Studio generates toolpaths. Build the plate layout with `p3d build-3mf` using a
[build job](BUILD_3MF.md) and an approved settings template. The template can be a
project, a sliced project containing the complete settings or the exported settings
JSON. Preserve printer, process and filament configuration. Keep your reference
files private. Use a dedicated copy of a single-plate project for the first comparison.

### Choose one runtime

**Native Linux.** Match the reference Studio version, CPU and profiles. The
[reviewed Ubuntu 24.04 release](https://github.com/bambulab/BambuStudio/releases/tag/v02.08.02.61)
is 02.08.02.61 for x86-64. The [image recipe](../docker/bambu-studio/Dockerfile)
records its exact asset and SHA-256. Compare them against the publisher's release
record. Set `STUDIO_FILE` and `STUDIO_SHA256` for this exact file. The example dependency
list targets Ubuntu 24.04. Resolve any missing runtime libraries before proceeding.

```sh
sudo apt-get install -y libgl1 libegl1 libglu1-mesa libgtk-3-0t64 libwebkit2gtk-4.1-0 \
  libgstreamer1.0-0 libgstreamer-plugins-base1.0-0 libsecret-1-0 libfuse2t64 locales
sha256sum "$STUDIO_FILE"
p3d setup bambu-studio --file "$STUDIO_FILE" --sha256 "$STUDIO_SHA256" --version 02.08.02.61
export P3D_BAMBU_RUNTIME=native
p3d bambu --datadir work/studio-help --help
p3d tool-report
```

Require Studio usage output, `bambu_studio.runtime` equal to `native`, the expected
`pinned_install.sha256` and working isolation. When available, the installed
`resources/hms` catalog can decode existing local health messages.

**Local container.** Follow the [fixed image build and startup check](../CONTRIBUTING.md#local-container-checks)
from the source checkout, then return to the workspace. Select `bambu_runtime = "container"`
or set `P3D_BAMBU_RUNTIME=container` in the environment. The engine requires a local image.
The [manual workflow](https://github.com/eladhay/p3d/blob/main/.github/workflows/bambu-studio-image.yml) tests CLI startup only.
It accepts no URL or digest inputs. Neither runtime's startup check proves slicing parity.

### Compare with the reference slice

Use the same project and plate. Keep each `--out` and `--datadir` separate. Slicing into
an existing output directory can remove previous G-code, checksum files and slice results.

```sh
p3d bambu --datadir work/info --info project.3mf
p3d slice project.3mf --out work/linux-slice --datadir work/linux-data > work/slice-summary.json
p3d build-3mf job.json --out work/built.3mf
p3d layers work/built.3mf --out work/layers.json
p3d slice work/built.3mf --out work/built-slice --datadir work/built-data > work/built-summary.json
```

Read each summary's `ok`, `warnings`, `gcode_files` and `result_path`. Require process
success, new G-code and a matching `result.json` with `return_code` zero and
`error_string` equal to `Success.`. Stop if any check fails. The following example assumes one sliced package
in each directory. Substitute the actual filenames. A raw G-code file can be inspected
separately, but it cannot stand in for verification of the final package.

```sh
p3d gcode-report reference/plate_1.gcode.3mf --result reference/result.json --output work/reference.json
python - <<'PY'
from pathlib import Path
import json
config = json.loads(Path("work/reference.json").read_text())["gcode"]["config"]
if not config:
    raise SystemExit("Reference CONFIG_BLOCK is empty")
with Path("work/expected.json").open("x") as output:
    json.dump(config, output, indent=2)
PY
p3d gcode-report work/linux-slice/plate_1.gcode.3mf --result work/linux-slice/result.json \
  --expect-settings work/expected.json --output work/linux.json
p3d gcode-report work/built-slice/plate_1.gcode.3mf --result work/built-slice/result.json \
  --expect-settings work/expected.json --output work/built.json
```

Compare all three reports. Require the same effective settings, plate positions,
per-part filament assignments and layer counts. `--expect-settings` checks each
supplied key. Also look for unexpected additional keys. Compare tool sequence,
filament changes, critical layers, warnings, print time and grams per filament.
Use approximately 1% as an initial comparison threshold for time and mass. Investigate
differences in versions, profiles, layout and supports before changing the threshold.
Review actual first layers, overhangs, bridges and supports even when totals match.

## Phase 4 — add secondary tools only when needed

See [optional dependency versions](OPTIONAL_DEPENDENCIES.md). Confirm wheel availability
for the target interpreter and CPU before installing CadQuery or PyMeshLab. The
`cad` and `corroborate` extras belong to a separate optional environment. Set
`automation_python` to its Python executable. For PrusaSlicer, verify the publisher's
Linux build and set `prusaslicer_bin` to its executable. Check `p3d tool-report` and
test each selected tool with a trusted synthetic example. These runners do not use
the native Studio and OpenSCAD sandbox. PrusaSlicer output is for comparison only.

## Phase 5 — check printer boundaries

Run `p3d live capabilities`. It must show no printer transport. The offline
`p3d live-state` command interprets existing files only. Neither the former device
probes nor their plugin tests ship here. Requests for reads, monitoring, lights,
camera, nozzle mapping, submission or control remain unavailable. Do not copy
session files, import device credentials or change printer network modes for this
migration. If the workflow requires live access, record that as an unresolved gap.

## Phase 6 — keep the optional agent separate

The core migration needs no AI service. Run `python -m unittest tests.test_agent`
from the checkout for fake-client coverage. Read `p3d rules --doc agent-privacy.md`
before considering `p3d agent`. The optional SDK sends task and tool data externally.
Keep credentials and private projects out of the test environment.

For separately authorized use, the `agent` extra provides the client. The command
takes a task and `--workspace`. Limit it to a new directory containing only material
approved for disclosure. The client reads `ANTHROPIC_API_KEY` from its environment.
Keep that value out of the repository, examples, shell history and logs. Never give
it to an offline test run. The configured model name is a setting whose availability
must be verified separately.

## Phase 7 — review the exact artifact

Run the [verification ladder](SKILL_MAPPING.md#verification-ladder) on the project.
For the final sliced package, inspect the exact file and render the review bundle.
Use the matching slice summary, effective settings and results from Phase 3.

```sh
p3d verify work/built.3mf --out work/project-review
p3d approval-bundle work/built-slice/plate_1.gcode.3mf --output-dir work/review \
  --result work/built-slice/result.json --expect-settings work/expected.json
p3d preflight work/built-slice/plate_1.gcode.3mf --out work/preflight \
  --slice-result work/built-summary.json --approval-manifest work/review/bundle-manifest.json
```

This minimal example deliberately leaves evidence gaps. Inspect `preflight-record.json`.
Add a job contract with `--job` and any available matching evidence separately. Supply
`--ladder` only for a record bound to the exact artifact hash. A project review cannot
substitute for a review of the sliced package. The verdict always remains **preflight
only**. Any later transfer, physical checks, print authorization and physical outcome
are separate operator decisions outside p3d.

## Decommission checklist

- [ ] Core tests and real isolation pass. Tool paths and installs no longer depend on the previous host.
- [ ] Used export and slicing routes match the reference inputs within documented tolerances.
- [ ] A representative model has a build, geometry review, layer analysis, exact slice review and preflight record.
- [ ] Optional tools needed for the workflow pass their own tests. Remaining unavailable operations are recorded.
- [ ] Retain the accepted settings, digests, reports and any independently confirmed physical outcome privately.
- [ ] Keep any workflow still needed for unresolved checks. No device access or deletion is part of this guide.
