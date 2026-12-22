# `p3d build-3mf` — print projects prepared entirely in-engine

`p3d build-3mf job.json --out outputs/project.3mf` turns meshes into a Bambu Studio project: orientation,
plates and placement, per-part filament slots, declared setting changes. Bambu Studio is used afterwards
only to convert that project into G-code (`p3d slice`). No GUI, no desktop app, no Mac.

```
p3d openscad -o work/body.stl body.scad             # or any STL / OBJ / PLY / 3MF source
p3d build-3mf job.json --out outputs/figure.3mf     # prepare (this document)
p3d slice outputs/figure.3mf --out work/slice --datadir work/bambu-data
p3d verify outputs/figure.3mf --out work/verify --gcode work/slice/plate_1.gcode.3mf --result work/slice/result.json
p3d preflight work/slice/plate_1.gcode.3mf --out work/preflight ...
```

## Job file

Paths are relative to the job file.

```json
{
  "title": "figure v3",
  "settings": "accepted/last-good.gcode.3mf",
  "settings_overrides": {"layer_height": "0.12", "enable_support": true},
  "filament_colours": {"3": "#C0392B"},
  "spacing_mm": 6,
  "plate_names": ["body", "small parts"],
  "objects": [
    {
      "name": "figure",
      "plate": 1,
      "rotate_deg": [0, 0, 45],
      "settings": {"wall_loops": "4"},
      "parts": [
        {"mesh": "work/body.stl", "name": "body", "filament": 1},
        {"mesh": "work/eyes.stl", "name": "eyes", "filament": 3},
        {"mesh": "work/logo.3mf", "select": "logo", "filament": 2, "translate_mm": [0, -12, 30]}
      ]
    },
    {"name": "pin", "plate": "auto", "parts": [{"mesh": "work/pin.stl", "filament": 1,
                                                "settings": {"sparse_infill_density": "100%"}}]}
  ]
}
```

| key | meaning |
|---|---|
| `settings` | **Required.** An accepted project `.3mf` / `.gcode.3mf` (its `Metadata/project_settings.config` and Studio version tag are used) or that config as JSON. This is the complete printer + process + filament configuration; the engine never invents one. |
| `settings_overrides` | Changes to existing keys only. Unknown keys, list keys given a different length, and the bed keys (`printable_area`, `printable_height`, `bed_exclude_area`, `extruder_printable_area`: the bed the parts are checked and placed on comes from the template) are refused. Every change is reported in `settings_diff` and stored in `Metadata/p3d_build.json`. |
| `filament_colours` | Recolour template filament slots (`#RRGGBB`). The number and order of slots never changes. |
| `objects[].parts[]` | One mesh per part. `filament` is a template slot (1-based). `subtype`: `normal_part` (default), `negative_part`, `modifier_part`, `support_blocker`, `support_enforcer`. A multi-mesh source needs `select` so every colour region keeps its own filament (regions are never merged). |
| `rotate_deg` / `translate_mm` | Part transforms place parts relative to each other (source coordinates are kept, so parts exported in a shared frame need none). The object's `rotate_deg` is the print orientation. Degrees about fixed X, then Y, then Z. |
| `plate` | `1`..`36`, or `"auto"` for the first plate with room. A fixed plate that is full is an error: nothing is moved to another plate silently. |
| `position_mm` | Optional `[x, y]` object centre on the plate. Checked (bed, spacing, excluded area), never moved. Without it the object is packed bottom-left, preferring the region every nozzle reaches, and the plate's group is centred. |
| `settings` (object / part) | Per-object or per-part values for existing single-value keys, written where Studio reads them (`model_settings.config`). |
| `application` | Only when the template carries no Studio version: `"BambuStudio-<version>"`. |

## What it checks

Refused before anything is written: missing/unreadable meshes, unknown settings, bad filament slots, an object
taller than `printable_height` or wider than the bed in its orientation, explicit positions off the bed or too
close to another object / excluded bed area, no room on a fixed plate, more than 36 plates.

Reported as warnings: an object outside one nozzle's printable area (dual-nozzle printers such as the H2C — its
filaments must then be mapped to the other nozzle), an object on the prime-tower anchor of a multi-filament
plate.

Reported as evidence: per-object bed-contact area (real downward facets at Z=0, not bounding boxes), per-part
topology (watertight, winding, bodies, volume), and a **round-trip**: the written file is re-read with the
engine's independent Bambu reader and every vertex is compared with the intended world position (the build
fails above 1e-4 mm). That round-trip is engine evidence, not proof that Studio loads the file the same way —
`p3d slice` + `p3d gcode-report` are the native check.

## File layout (mirrors Bambu Studio 02.08.02.61, `bbs_3mf.cpp`)

* `3D/3dmodel.model` — one object per printed object, `<component p:path=…>` per part, build item = position on
  the plate; `Application` = the template's `BambuStudio-<version>` (Studio honours project settings and plate
  lists only for files with that tag, and does not re-arrange them when slicing from the CLI).
* `3D/Objects/object_N.model` — the part meshes, vertices exactly as read from the source file.
* `Metadata/model_settings.config` — names, `extruder` (filament slot), subtype, `matrix`, source file,
  per-object/per-part settings, plates with their `model_instance` lists.
* `Metadata/project_settings.config` — the template configuration plus declared overrides.
* `Metadata/p3d_build.json` — provenance: job hash, template record, settings diff, layout, warnings.

Plate N sits where Studio expects it: columns = `compute_colum_count(plates)`, stride = 1.2 × printable
width/depth, later rows at negative Y.

Not produced: plate thumbnails (Studio renders them while slicing), per-face colour painting, variable layer
height profiles. Painted projects are edited with the byte-preserving tools (`p3d edit-3mf`) instead.
