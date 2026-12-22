# Bambu preflight record

Run `p3d preflight ARTIFACT --out DIRECTORY` to prepare a private, non-authorizing review. Read `p3d preflight --help` for the evidence inputs. This distribution cannot observe the printer, obtain a protected nozzle map or camera image, submit a job or control it.

## What to retain privately

Keep the source and final artifact, their project-relative paths, byte sizes, modification times and SHA-256 hashes together with the following evidence. Use a dedicated private working directory. Generated files can include absolute paths. Review them before sharing.

- The original request and locked job contract, including the intended printer and plate profile, plate index, orientation, nozzle assumptions, logical materials and colors, support and brim strategy, functional surfaces and strength requirements.
- A per-filament map, any component bill of materials, and the result of checking local stock and fit separately.
- The verification ladder, native slice result, effective-settings assertions, tool and material sequence, warnings, time, mass and per-filament use.
- The approval-bundle manifest and exact rendered-view hashes. Inspect the actual views as well as the manifest.
- Any independently obtained, sanitized state summary with its associated evidence record. Keep the underlying inputs private. Record the observed source slots and Auto Refill groups.
- Explicit physical confirmations, unresolved facts and the protected operations the engine cannot perform.

## Match the inputs

`--job` takes the JSON job contract. Its `filament_mapping` entries use `logical_filament`, `source`, `material_profile` and `color`. G-code tool `T0` corresponds to logical filament 1. Cover every active tool and give each logical filament a single consistent physical source. A source cannot hold two different materials or colors. Keep reserve spools separate from the primary mapping. A proposed mapping cannot confirm actual routing.

Use `--ladder` only for the matching artifact. A source-project report does not establish the hash of the sliced package. Preserve both records and keep the mismatch visible. A checkpoint, failed level, partial check, skipped check or pending judgment remains open.

`--slice-result` expects the engine's slice report listing the files produced. Keep the native `result.json` referenced by it. Confirm that the output set contains the exact artifact hash and review all warnings. Use `--approval-manifest` for a bundle that reports the same hash, a valid artifact and no change during evidence generation.

`--live-summary` reads existing local evidence only. The checks in [offline evidence](headless-bambu-evidence.md) describe how missing or stale data is handled. `--bom` attaches a component list without verifying stock. `--confirmations` accepts specific physical observations. Record only facts actually established.

## Physical checklist

Check that the bed is clear, the plate is seated and matches the job, the surface is prepared and the motion envelope and waste path are clear. Confirm the installed nozzles, filament condition and dryness, sufficient quantity and physical loading of any external spool. Never mark an unknown observation as confirmed to clear a gap.

## Handoff

Read `preflight-record.json`, especially `unresolved_gaps` and `transport_blockers`. A completed report or earlier passing check cannot create print authority. A changed artifact or setup requires new review.

Never include credentials, access codes, serial numbers, raw session configuration, raw telemetry, device identifiers or camera access material. Built-in checks cannot recognize every sensitive value.

The handoff must state **PREFLIGHT ONLY — UI-FREE SUBMISSION UNAVAILABLE**, identify the exact hash and list every remaining physical and authorization gap. Never claim `ready`, `submitted`, `printing` or `first layer passed`.
