# Offline Bambu evidence and command boundary

State whether a finding comes from an actual artifact, a saved observation, a physical check, a synthetic fixture or source inspection. Neither source code nor a successful decoder test can establish a live capability.

## Current capability matrix

| Capability | Status | Evidence and boundary |
| --- | --- | --- |
| Native slicing and artifact inspection | Offline | The configured Linux Bambu Studio runtime produces slice outputs. The engine can inspect existing packages independently. |
| Saved printer, AMS and HMS observations | Local files only | The engine can summarize supplied files and check their internal consistency. It cannot obtain or refresh them. |
| Printer inventory, tasks and firmware | No live reads | A saved value describes what was reported at its recorded time. |
| Chamber lights, motion and settings | Unavailable | No live control is included. |
| Exact hardware nozzle mapping | Unavailable | A project assignment or active-tool indication cannot prove the installed route. |
| Camera and physical plate inspection | Unavailable | A preview or supplied image cannot establish a current device view. |
| Submission, pause, resume and cancel | Unavailable | A local record or approval bundle cannot operate a printer. |

Keep the configured workflow unchanged. Do not change printer mode, use another application, request credentials or seek an alternate access route to fill a missing observation.

## Evidence labels

- **Artifact-verified.** The operation succeeded on the identified artifact and its reported outcome was checked directly. Record the tool version, input hash and resulting files.
- **Saved observation.** A timestamped record describes a particular source at a particular time. Keep the provenance and freshness limits explicit.
- **Physically confirmed.** Record who checked the specific condition privately, which setup they inspected and when. Limit the conclusion to what was observed.
- **Fixture-tested.** A synthetic input exercises a deterministic path. It cannot prove network, account, firmware or printer behavior.
- **Source-audited.** Source identifies an interface or code path. Authorization and runtime success remain unproven.
- **Unavailable.** Stop before the operation. Report the missing evidence explicitly.

After any relevant application, firmware, configuration, tool or authorization change, reassess affected claims. An isolation failure is evidence about the environment. It cannot establish an authentication, protocol or printer fault or authorize a broader retry.

## Private evidence handling

Keep all saved observations, local logs and derived evidence under restricted access outside the source tree, public examples and any optional model workspace. Use private directories and owner-only files. A sanitized summary does not make the surrounding directory safe to share. Never expose raw telemetry, serials, RFID or tray identifiers, task details, account configuration, credentials, access materials or camera data. Retain only what is necessary under the applicable retention decision.

Reviewing an existing file never grants permission to access a device. No live calls or automated retries form part of this workflow. Do not treat earlier authorization, a successful fixture or a saved file as new approval.

## Reviewing saved observations

`p3d live-state` is an offline parser. On an authorized local input, distinguish source timestamps from the time the summary was generated. Inspect individual updates before depending on a combined value. Look for missing, delayed or out-of-order observations and state that no current observation is available if the record cannot support one. Keep summary output outside any directory whose contents are already bound to an evidence digest.

When `p3d preflight` receives an existing summary, it checks the accompanying sanitized evidence record in the same directory. Its file count and SHA-256 cover the other regular, non-symlink JSON files, in sorted filename order, including their names, lengths and bytes. Changing a member, adding a JSON file or removing one invalidates that binding. This checks consistency only. Never reconstruct missing records or modify timestamps to make a check pass.

- Match the intended printer and active job independently. Confirm the observation covers the relevant state. Check the device timestamp and the evidence record separately. The preflight flags ages above ten minutes, times more than thirty seconds in the future, and device timestamp regressions. A sufficiently recent record can still become obsolete after a physical change.
- Establish whether required temperatures were reported and review their actual values. Presence alone cannot prove an acceptable condition. Treat a print error, a busy or unknown state, missing material routes or trays, missing health information and incomplete observations as gaps. The preflight recognizes only `IDLE` and `FINISH` as idle states.
- Report monitoring output separately from a complete observation. A sequence of partial updates cannot establish that every controlling field was observed or that a physical event occurred.

### Health alerts and Auto Refill

HMS decoding and Auto Refill grouping interpret recorded data. Require unique catalog resolution for each alert and review every active item. An empty list shows only that no item was reported in the supplied observation.

Treat a device-reported Auto Refill group as evidence of configured fallback membership. Verify each physical spool's condition, dryness, material, profile, color, usable quantity and feed path separately. External-spool configuration cannot prove loading. Do not add an unnecessary color or tool change to consume a partial spool.

### Reading a saved material plan offline

The following checks explain how to review a proposed mapping. They do not operate
a machine or establish that a physical source was selected.

1. Map each active logical filament to one proposed physical source. Check
   material type, transparency and routing compatibility before comparing
   color. An exact process and material profile generally carries more weight
   than a nearby color. A color distance in CIE Lab can rank plausible choices
   but cannot prove identity or interchangeability.
2. Keep measured grams, a nominal spool mass and an estimated percentage in
   different fields. When an unambiguous nominal mass and a valid percentage
   are available, an estimate in grams is nominal mass times percentage divided
   by 100. Round only for reporting. A nominal 1,000 g spool at 18% suggests
   180 g. It supplies no evidence that the spool is dry, actually loaded or
   weighed. Conflicting records, unknown tare or an unclear source leave the
   quantity unverified.
3. For otherwise identical verified sources, prefer a depleted source only
   when the required amount and a compatible fallback are covered. Check that
   refill is enabled, the selected source belongs to exactly one relevant
   group and each reserve is compatible and usable. Count a shared reserve
   only once. Separate the planned primary from the observed primary.
4. Include support, purge and tower use in the estimate. Record the required
   amount, confidence, reserve and shortfall for each material. State separately
   whether fallback was observed operating on a real job.

### Active tool and routing

Separate the G-code tool sequence, current and target extruder indications, physical source slots and the actual nozzle route. Compare them for consistency. A configured profile, a reported extruder state or a proposed filament map cannot prove a production nozzle map. Record unresolved routes without guessing.

### Correlating observations

For an operation affecting several components, evidence must distinguish each component and correlate every acknowledgment with its own request. Confirm the eventual state of all affected components independently. Missing, duplicated or reordered observations require investigation. A send or callback alone cannot establish the physical outcome. This is an evidence standard only. The engine has no live command path.

## Offline artifact evidence

Create `work/` inside a private task workspace with a fresh output directory and a separate application data directory. Preserve the original project. Check the selected plate with `p3d slice --help`. A reused output directory can lose prior slice outputs during stale-file cleanup.

```sh
p3d slice model.3mf --out work/bambu-slice --datadir work/bambu-data > work/slice-report.json
```

Inspect its exit status, diagnostics and `work/slice-report.json`. Check the native `result.json` for a successful result and review its warnings. Match the selected plate to an actual output in `gcode_files`. A stale output from another run cannot establish success.

For the example below, substitute the exact path returned by your slice for the sample package name. Supply a reviewed JSON file of expected settings. If only raw G-code was produced, inspect it as such and leave package-specific evidence open.

```sh
artifact=work/bambu-slice/body.gcode.3mf
p3d gcode-report "$artifact" \
  --result work/bambu-slice/result.json \
  --expect-settings work/expected-settings.json \
  --output work/artifact-report.json
p3d approval-bundle "$artifact" \
  --output-dir work/approval \
  --result work/bambu-slice/result.json \
  --expect-settings work/expected-settings.json
```

The exact sliced package is authoritative for its toolpaths. Validate archive integrity, embedded G-code digest, effective `CONFIG_BLOCK`, tool and material activations, warnings, time, mass and purge overhead. Compare path complexity with a source control using `p3d toolpath`. Investigate unexplained feature totals and unexpected transitions.

Read `bundle-manifest.json` and its presentation manifest. Check the package hash before and after evidence generation and verify the hashes of the rendered views. Distinguish embedded top and isometric thumbnails from the paths drawn by `p3d layer-render`. Review up to eight evenly spaced layers, the first layers and underside, the final layer, all changes of tool and neighboring layers where available. Inspect the full bed, bounds and any reported out-of-bed segments. A fallback frame cannot establish the actual bed area.

Inspect each volume's first contact, first supported regions, support paths, floating starts, fine strokes and closure using both filament and feature views. A warning-free slice cannot confirm bed readiness, actual material routing, physical support stability or print success.

## Current print consequence

A local manifest, prior validation or existing evidence record cannot provide transport or authorization. Stop at [non-authorizing preflight](preflight-record.md). Never claim readiness, submission, printing or first-layer success from these files.
