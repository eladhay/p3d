# p3d

**A model-agnostic engine for assembling, preparing and checking Bambu Studio 3MF projects.**
One command line (`p3d`), one Python package, Linux only. Recover a possible assembled pose
from a plate layout, prepare a print project from meshes, or inspect an existing slice.

p3d grew out of two Codex skills, `local-3d-printing` and `bambu-safe-print`. The deterministic
tools run locally without an AI account, a printer connection or a hosted service.

**What you can do with it**

- **Assemble** a plate-layout Bambu project into a candidate pose, with validation and a preview 3MF.
- **Prepare** a print project from meshes: orientation, plates, filament slots, setting overrides.
- **Analyse** layers geometrically: first-layer contact, mid-air starts, overhangs, thin regions.
- **Slice** with Bambu Studio's own CLI in a sandbox, then **verify** the result on a seven-level ladder.
- **Record** a non-authorizing preflight for an exact artifact. p3d never sends a job to a printer.

## Contents

- [Quick start](#quick-start)
- [Workflows](#workflows)
- [Assembly at a glance](#assembly-at-a-glance)
- [Command reference](#command-reference)
- [How it is built](#how-it-is-built)
- [Safety model](#safety-model)
- [Platform: Linux only](#platform-linux-only)
- [Configuration](#configuration)
- [Development](#development)
- [Further reading](#further-reading)
- [License](#license)

## Quick start

Use CPython 3.11 or 3.12 in a Linux source checkout. For pinned builds and sandbox
prerequisites see [CONTRIBUTING.md](CONTRIBUTING.md).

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

The example builds a temporary disc and peg, solves it and writes the [two pictures below](#assembly-at-a-glance)
to `work/demo`. It needs no downloaded design. The default inventory is empty.
The explicitly selected example uses fictional stock. Keep your own inventory in a separate file
outside the checkout. The [inventory guide](p3d/knowledge/data/component-inventory.md) covers its lifecycle.

To work on a model of your own, switch to a dedicated workspace with a copy of your project.
Choose a fresh output directory for each run. Assembly and layer analysis work without Studio.

```sh
p3d three-mf-report project.3mf
p3d assemble project.3mf --out work/assemble
```

The command reports elapsed time, memory and a verdict. Here is a shortened example
for a saved copy of the [synthetic disc and peg](docs/ASSEMBLY_EXAMPLE.md).
Timings and memory vary by machine.

```console
$ p3d assemble disc.3mf --out work/assemble --effort fast
[   0.0s     561MB] loaded 2 volumes, 1792 faces
[   0.0s     561MB] loose parts: 2 objects, positions unknown; scales {1: 1.0, 2: 1.0}
[   1.8s     561MB] placing group1: seated in clear recess at [0.0, 0.0, 6.1] (fill 0.321, 1.0 s)
[   4.7s     561MB] seating group1 along its insertion axis: seated: bottoms out on the pocket floor (pocket 2.861 mm, inserted 2.861 mm)
[   5.2s     594MB] validation done
...
accepted=True status=solved groups=2 components=1 ambiguous=[] failures=[]
$ ls work/assemble
assembly-report.json  disc-assembled-preview.3mf
```

`p3d assemble` exits with code 0 on acceptance and 2 on rejection. Inspect the verdict
and reasons in `work/assemble/assembly-report.json`. The usual preview name is
`<project>-assembled-preview.3mf`. Keep the original plate layout for slicing.
A connected assembly can require separate prints and manual assembly.

## Workflows

### Recommended workflow

```mermaid
flowchart TD
    src["Bambu Studio project (.3mf)"] --> asm["p3d assemble<br/>does every part fit?"]
    mesh["Meshes or OpenSCAD"] --> build["p3d build-3mf<br/>prepare a print project"]
    asm -->|"solved"| layers["p3d layers<br/>printability per part"]
    asm -->|"needs_judgment / failed"| review["Read assembly-report.json<br/>re-run with<br/>--diagnostic-preview"]
    review --> asm
    build --> layers
    layers --> slice["p3d slice<br/>sandboxed Bambu Studio"]
    slice --> verify["p3d verify<br/>seven-level ladder"]
    verify --> pre["p3d preflight<br/>non-authorizing record"]
    pre --> person(["A person prints it<br/>p3d never submits a job"])
```


For slicing, install a trusted Bambu Studio AppImage or build the [local container](CONTRIBUTING.md).
Verify the exact asset and its SHA-256 against an independent publisher record first.
With `STUDIO_FILE` set to the local AppImage and `STUDIO_SHA256` to that digest, the
native installer verifies the file before extracting it.

```sh
p3d setup bambu-studio --file "$STUDIO_FILE" --sha256 "$STUDIO_SHA256"
```

Keep Bubblewrap isolation enabled and use a fresh Studio data directory.
Set the workspace root in [configuration](#configuration) before launching external tools.
Use the paths actually returned by the slicer in place of the example plate filename below.

### Assemble an existing Bambu project

```sh
p3d assemble project.3mf --out work/assemble      # solve the assembled pose, validate, write a preview 3MF
p3d layers project.3mf --out work/layers.json     # check printability of every part on every plate
p3d slice project.3mf --out work/slice --datadir work/bambu-data
```

### Prepare and verify a new print

```sh
p3d init .                                        # creates work/ (temporary) and outputs/ (final)
p3d build-3mf job.json --out outputs/model.3mf    # meshes -> print project (docs/BUILD_3MF.md)
p3d slice outputs/model.3mf --out work/slice --datadir work/bambu-data
p3d verify outputs/model.3mf --out work/verify --gcode work/slice/plate_1.gcode.3mf
p3d preflight work/slice/plate_1.gcode.3mf --job job.json --ladder work/verify/ladder.json --out work/preflight
```

`p3d verify` runs the verification ladder and reports each level as `passed`, `failed`, `partial`,
`needs_judgment` or `not_run`. It never upgrades a visual check into collision validation. `ladder.json` is
saved after every level (`status: incomplete`, the level in progress as `stage`, unreached levels counted as not
run) and marked `complete` at the end, so a level that fails or a run killed for memory keeps the finished
levels; an earlier run's record is replaced before any work, including the native slice of `--slice-project`.
`p3d preflight` lists an incomplete ladder as a gap. In the job's `filament_mapping`, `logical_filament` is the
one-based filament slot (G-code tool `T0` is slot 1); every tool the G-code uses needs a complete row, and rows
that disagree (one slot mapped two ways, one source given two materials or colours) are gaps. Progress lines
(time, peak memory) go to stderr.

### Hand a task to the agent

The optional agent calls an external provider. Read [the data-sharing guide](p3d/knowledge/data/agent-privacy.md)
first. The task, model-accessible file contents and tool results may leave your machine. Give it only
a dedicated workspace with data you are authorized to share. Keep API keys and private records outside it.
The following optional example requires provider access and an `ANTHROPIC_API_KEY` in the environment.

```sh
python -m pip install '.[agent]'
p3d agent "Scale the vase to 120% but keep the 8 mm bore" --workspace work/example-vase
```

Tool results reach Claude as JSON of at most 60,000 characters; a larger one has its lists and strings
shortened (marked `output_shortened`), never cut mid-document. The `assemble_project` tool always gives the
verdict whole (`status`, `failures`, `judgment_items`, `unattached`, the preview paths) and the path of the full
`assembly-report.json`.

## Assembly at a glance

| stored in the project | after `p3d assemble` |
|:---:|:---:|
| ![A disc with a hole and a peg lying on its side next to it](docs/images/assemble-before.png) | ![The peg turned upright and seated in the hole](docs/images/assemble-after.png) |
| a disc with a blind hole, and a peg stored on its side | the peg is turned, pushed in until it bottoms out, and judged `seated` |

The pictures come from a synthetic project rendered with the engine's own renderer
(`docs/images/make_readme_images.py` regenerates them).

```mermaid
flowchart LR
    p["Bambu project"] --> q1{"Usable saved<br/>assembly view?"}
    q1 -->|yes| s1["Decode rigid groups<br/>keep what fits, search the rest"]
    q1 -->|no| q2{"Multi-part objects or<br/>no source offsets?"}
    q2 -->|yes| s2["Loose parts: anchor the largest<br/>seat parts in clear recesses"]
    q2 -->|no| s3["Recover authoring frames<br/>ICP for stray parts"]
    s1 & s2 & s3 --> v["Validate contacts<br/>and collisions"]
    v --> q3{"Accepted?"}
    q3 -->|no| g["Assembly graph: re-attach parts<br/>by joints, cut faces, rods, contact"]
    q3 -->|yes| r["assembly-report.json<br/>+ preview 3MF"]
    g --> r
```

`p3d assemble` is one engine. It picks a placement strategy from what the project contains, and when placement
leaves a project unaccepted, the assembly-graph stage re-attaches the parts and its tree replaces the placement
when it ranks higher (a tree whose only doubt is its untrusted joints ranks as solved here, and on a tie the
tree wins when the saved view turned out to be an exploded layout):

| the project has… | what the engine does |
|---|---|
| **a kit plate** (one mesh holding several parts laid out apart on the bed) | splits it into its parts first, each an object of its own with no saved place ([details](docs/ASSEMBLY.md#choosing-a-strategy)) |
| **Studio's saved assembly view** | decodes it into rigid groups (joining imports of one scene, and parts whose recorded source offsets rebuild one modelling scene), keeps groups that already fit, places the rest by a budgeted signed-distance search, refines, and uses Bambu cut connectors as evidence ([details](docs/ASSEMBLY.md#strategy-1-saved-assembly-view)) |
| **any result with every part placed** | whole-model checks: does it stand upright (a Y-up scene, or a result that stands only tipped, is turned to the axis it stands level on), and are its flat faces covered; a failure is a judgment item |
| **loose parts** (no usable saved view; multi-part objects or no recorded offsets) | anchors the largest object, seats parts into clear recesses of what is placed, searches for the rest |
| **no usable saved view, one volume per object, recorded offsets** | recovers each part's authoring frame from `source_offset`, then solves stray parts by plane-anchored ICP |
| **a rod with no saved position** spanning a gap between two placed pieces | places it end to end across the gap (the bridge rule) |
| **an unaccepted placement** | the assembly-graph stage: re-attaches parts one evidence-backed edge at a time (saved poses, pocket/peg joints, matching cut faces, rods, seats and resting contact, or, for a file that kept its parts' orientations with no saved places, a fit search for where each part's surface fits closest against the others), picks the best collision-free tree and lets chains hang, and replaces the placement when it ranks higher (above); spare variants (unless imported as a file of their own), unplaceable tiny parts and close alternatives (weighed against the designer's photos) become judgment items ([details](docs/ASSEMBLY.md#assembly-graph-stage)) |

Previews are centred on the project's own bed (on multi-nozzle printers, on the area every nozzle reaches) and
report whether they fit it. Progress lines carry elapsed time and peak memory, and `assembly-report.json` is
checkpointed as each stage starts (`status: incomplete`, never accepted), so a run killed for memory or time still
leaves a report.

| `status` | meaning | exit |
|---|---|---|
| `solved` | placement and connectivity passed the engine’s geometric checks | 0 |
| `needs_judgment` | placed, but a person should check something, listed in `judgment_items` (ambiguous placement, modelled interference, a part standing proud, unattached or spare parts, weak evidence, a result that does not stand) | 2 |
| `failed` | a placement error: a part inside another, or overlap deeper than the line width | 2 |
| `unsolved` | nothing in the project to recover a pose from | 2 |
| `incomplete` | a checkpoint from a run that was killed or errored; never a verdict | — |

Every contact is judged against the project's own layer height and line width.

| option | effect |
|---|---|
| `--effort fast\|normal\|thorough` | placement search budget per group for the saved-view and loose-parts strategies (frame recovery and the graph stage ignore it); cost is estimated up front and logged, no timeouts |
| `--no-preview` | report only |
| `--diagnostic-preview` | also export a non-printable candidate the regular preview cannot show (a failed result, unplaced parts, spare variants) as `-diagnostic-preview.3mf`, labelled `diagnostic_unaccepted`; never changes acceptance |
| `--graph-out DIR` | write `graph.json` and `graph.html` (the parts, chosen tree and rejected candidates) when the graph stage runs; otherwise `graph.json` says why it did not |
| `--params FILE` | run with other tuned thresholds (JSON; unknown keys are an error, missing ones take the defaults; see [docs/ASSEMBLY.md](docs/ASSEMBLY.md#tuned-thresholds---params)); the report records their hash |

The full method, step by step, is in **[docs/ASSEMBLY.md](docs/ASSEMBLY.md)**.

## Command reference

Run `p3d <command> --help` for every option.

**Assembly and preparation**

| command | what it does |
|---|---|
| `p3d assemble` | solve a plate-layout Bambu project into its assembled pose (+ preview 3MF) |
| `p3d params` | print the assembly engine's tuned thresholds as JSON, for `p3d assemble --params` |
| `p3d build-3mf` | build a Bambu project 3MF from a job file: meshes, orientation, plates, filaments, settings |
| `p3d layers` | native geometric layer analysis per printed part, no slicer needed |
| `p3d edit-3mf` | mesh-only edit: move vertices in a box; every other member stays byte-identical |
| `p3d config-3mf` | derive the model-free, G-code-free config archive from a sliced G-code 3MF |

**Slicing and tools**

| command | what it does |
|---|---|
| `p3d setup bambu-studio\|openscad` | install a pinned, checksum-verified official AppImage |
| `p3d tool-report` | which tools and runtimes are installed; starts nothing |
| `p3d slice` | sandboxed Bambu Studio slice plus `result.json` acceptance check |
| `p3d bambu` | Bambu Studio CLI with an isolated data dir; never opens the GUI |
| `p3d openscad` | pinned OpenSCAD runner; arguments pass through |
| `p3d prusa` / `cadquery` / `pymeshlab` | secondary tools, for corroboration only |

**Inspection and evidence**

| command | what it does |
|---|---|
| `p3d mesh-report` | mesh topology and dimensions (`--require-watertight`) |
| `p3d compare-meshes` | compare two meshes (`--require-same-topology`) |
| `p3d three-mf-report` | 3MF members and metadata, optionally against another (`--compare`) |
| `p3d assembly-report` | 3MF bounds, and whether saved offsets form a coherent pose candidate |
| `p3d mating-plane` | contact between two parts along an axis |
| `p3d bed-contact` | real horizontal bed-contact area per volume |
| `p3d views` | front/rear/left/right/top/bottom/isometric PNGs |
| `p3d tolerance` | resolve a fit dimension from a tolerance stack; refuses double compensation |
| `p3d gcode-report` | G-code evidence, optionally checked against expected settings |
| `p3d toolpath` | G-code per-feature segment statistics (+ complexity against a control) |
| `p3d layer-render` | render chosen or automatically picked layers of a sliced G-code 3MF |
| `p3d approval-bundle` | layer renders and evidence for a person to review |

**Verification and records**

| command | what it does |
|---|---|
| `p3d verify` | the seven-level verification ladder |
| `p3d preflight` | a non-authorizing preflight record for one exact artifact |
| `p3d legacy-preflight-guard` | the legacy deterministic check for a preflight record |
| `p3d inventory` | component inventory: list, BOM check (rows for one item are summed; whole, non-negative quantities; only delivered, non-quarantined stock counts), receive, measure (needs a measured value), reserve, consume |
| `p3d rules` | learned defaults, the ladder and reference docs (`--topic`, `--ladder`, `--doc`, `--list-docs`) |


**Printer and agent**

| command | what it does |
|---|---|
| `p3d print` | refuses submission |
| `p3d live capabilities` | lists supported checks and unavailable operations. Read-only capture and chamber lights are disabled in this distribution. |
| `p3d live-state` | interprets an existing local capture without communicating with a printer |
| `p3d agent` | gives the optional external assistant a task and a dedicated project directory |
| `p3d init` | creates `work/` and `outputs/` |

### More examples

Supply your own files, selection box, dimensions and expected settings. Review a
selection on a copy before making a mesh-only edit.

```sh
p3d mesh-report part.stl --require-watertight
p3d three-mf-report new.3mf --compare old.3mf --require-unchanged-metadata
p3d edit-3mf in.3mf out.3mf --member 3D/Objects/object_1.model --box-min 0 0 0 --box-max 5 5 2 --delta 0 0 1
p3d mating-plane parent.stl child.stl --axis 0 0 1 --max-separation 0.1
p3d views model.3mf --out work/views
p3d tolerance --measured 8.0 --uncertainty 0.1 --clearance 0.2 --feature hole
p3d gcode-report work/slice/plate_1.gcode.3mf --result work/slice/result.json --expect-settings expect.json
p3d approval-bundle work/slice/plate_1.gcode.3mf --output-dir work/approval --result work/slice/result.json
p3d inventory check-bom --file stock.json --bom bom.json
p3d rules --topic assembly
```

## How it is built

| layer | what it does | needs an LLM? |
|---|---|---|
| **Project preparation** | builds the Bambu project 3MF itself: orientation, plates and placement, per-part filament slots, declared setting overrides on an accepted template; bed, height, spacing and nozzle-reach checks; vertex round-trip ([docs/BUILD_3MF.md](docs/BUILD_3MF.md)) | no |
| **Assembly** | saved-view decoding, rigid and recess placement, cut connectors, frame recovery, contact validation, whole-model checks, and the assembly-graph stage (joints, cut faces, rods, seats, part names, designer photos) ([docs/ASSEMBLY.md](docs/ASSEMBLY.md)) | no |
| **Deterministic core** | source freshness, mesh and 3MF topology and dimensions, change scope, bed contact, mating planes, G-code evidence, layer and approval renders, tolerance stacks, inventory, byte-preserving 3MF edits, preflight record | no |
| **Tool adapters** | checksum-pinned official AppImages for OpenSCAD and Bambu Studio (Studio only generates G-code), run in a bubblewrap sandbox: no network, empty home, only the workspace writable, isolated Studio data dir. Docker images optional. PrusaSlicer, CadQuery and PyMeshLab for corroboration only | no |
| **Verification ladder** | the skill's seven levels as one pipeline | no |
| **Knowledge** | 26 engineering defaults, seven verification levels and ten guides, including the two workflow guides and the agent privacy guide. Query them with `p3d rules`. | no |
| **Agent** (optional) | Claude receives the two workflow guides and uses the [offline tools](p3d/agent/tools.py) to design in OpenSCAD, plan edits and evaluate checks that need judgment. | yes |

### Package layout

| package | contents |
|---|---|
| `p3d/assembly` | `p3d assemble`: pipeline, saved-view decoding, grouped/rigid/recess placement, cut connectors, frame-recovery solver, contact validation, whole-model checks, assembly graph (`graph.py`, `graph_view.py`, fit search `fit.py`), part-name vocabulary, photo comparison |
| `p3d/threemf` | reading, building, editing and writing Bambu 3MF projects, including the assembled preview |
| `p3d/mesh` | mesh I/O, reports, comparison, signed and exact distance, sections, mating planes |
| `p3d/slicing` | native geometric layer analysis |
| `p3d/gcode` | G-code evidence and toolpath statistics |
| `p3d/verify` | the verification ladder, bed contact, rendered views |
| `p3d/tools` | pinned installs, sandbox, Bambu Studio, OpenSCAD and secondary tool runners |
| `p3d/preflight`, `p3d/live` | preflight records, offline checks and explicit refusals for live operations |
| `p3d/knowledge`, `p3d/inventory` | rules and reference docs; component inventory |
| `p3d/agent` | the optional Claude agent and its tools |
| `p3d/cli.py`, `config.py`, `telemetry.py`, `fsutil.py` | CLI entry point, configuration, progress and memory logging, file helpers |

## Safety model

- **Preflight only.** `p3d print` always refuses. The public package has no live printer transport.
  Read-only capture, lights, camera, exact nozzle mapping, submission, pause, resume and cancel
  are unavailable even with approval phrases. The optional agent has no printer tool.
- **Evidence stays specific.** A preview, an offline slice and an actual physical result answer
  different questions. A preflight record authorizes no device operation. Keep unresolved evidence
  visible and review the exact artifact before any independent print decision.
- **Protect sources and private data.** Work on copies and use new output paths. Keep personal
  inventory offline. The agent sees empty stock and can request only reviewed reference guides.
  Avoid credentials in inputs and reports. See [SECURITY.md](SECURITY.md) for private reporting.
- **External tools.** Use only trusted software and inputs. Keep native sandboxing on. Isolate
  each project from secrets, unrelated work and device access. The Studio container must be present
  locally before a run. See the [toolchain guide](p3d/knowledge/data/automation-toolchain.md).

## Platform: Linux only

The supported environment is Linux on x86-64 or arm64. Native tool availability depends on architecture.
The separate Studio image recipe targets Linux amd64. The [Linux setup guide](docs/REMOVE_MAC_DEPENDENCY.md)
covers the platform checks and the [command mapping](docs/SKILL_MAPPING.md) identifies the
limits of the offline toolset. Portability tests guard against desktop-only runtime dependencies.

## Configuration

Copy [config.example.toml](config.example.toml) to `~/.config/p3d/config.toml` (or point `P3D_CONFIG` at it).
Every key is optional and documented in that file. Defaults: pinned installs from `p3d setup`, bubblewrap
sandbox on, Docker only as an alternative (pinned OpenSCAD 2026.01.19 image digests kept).

`P3D_GRAPH_CACHE=DIR` caches the assembly-graph stage's feature extraction, joint searches and fit-search places between runs (a
development aid; see [docs/ASSEMBLY.md](docs/ASSEMBLY.md#assembly-graph-stage)). `P3D_GRAPH_PARAMS=FILE` runs
`p3d assemble` with the tuned thresholds in that file when no `--params` is given.

## Development


For an editable checkout, run `python -m pip install -e .` in a dedicated environment.
The [contribution guide](CONTRIBUTING.md) explains pinned builds and the sandbox prerequisites.

```sh
python -I tools/release_check.py
python -m tools.check_isolation
python -m unittest discover -s tests -t . -v
```

Run the isolation check as an unprivileged Linux user. Tests use generated fixtures and
fake model clients. Test workspaces created by `tests.helpers.temp_dir(self)` are removed
at the end of each test. The [test workflow](https://github.com/eladhay/p3d/blob/main/.github/workflows/tests.yml) runs on Ubuntu
with Python 3.11 and 3.12 for public main pushes and pull requests, subject to fork approval.
The Python 3.12 job also builds and checks the offline engine image.

## Known measurement limit

The voxel distance field can report a nonzero distance at a surface. On the generated
12 mm cube, the face centres read up to 0.25 mm away from the true surface at 0.5 mm
spacing and 2 mm padding. Grid alignment affects the error. Confirm close fits against
the triangle surfaces and check the full insertion path. Reproduce the comparison with
`python -m unittest tests.test_surface_reference`.

## Further reading

| document | what it covers |
|---|---|
| [docs/ASSEMBLY.md](docs/ASSEMBLY.md) | `p3d assemble` step by step: strategies, verdicts, diagnostic previews, `p3d layers` |
| [docs/BUILD_3MF.md](docs/BUILD_3MF.md) | `p3d build-3mf` job files and how the project 3MF is written |
| [Synthetic assembly example](docs/ASSEMBLY_EXAMPLE.md) | Rebuild the disc and peg and inspect seating. |
| [Assembly case study](docs/ASSEMBLY_CASE_STUDY.md) | Diagnose misleading saved positions and a low-error fit that collides. |
| [Command mapping](docs/SKILL_MAPPING.md) | Match each workflow to the command and review its coverage. |
| [Linux setup](docs/REMOVE_MAC_DEPENDENCY.md) | Install and check each tool independently. |
| [Optional dependencies](docs/OPTIONAL_DEPENDENCIES.md) | Compare historical versions with the supported build. |
| [Regression plan](docs/ROADMAP.md) | Reproduce unresolved issues and report ambiguous cases. |
| [Engineering guides](p3d/knowledge/data/SKILL.local-3d-printing.md) | Work through design, tolerances, geometry, process settings, evidence and preflight. |

## License

p3d is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE.md](NOTICE.md) for attribution and third-party software notices.
