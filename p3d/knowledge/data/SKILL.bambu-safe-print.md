---
name: bambu-safe-print
description: Prepare and review a Bambu Lab print project offline. Validate the exact artifact, toolpath, intended plate, material assignments and available physical evidence. Identify missing evidence and stop before any printer operation.
---

# Bambu Safe Print

Prepare an exact, reviewable job. Never turn missing evidence into permission to operate a printer. The engine stops at a non-authorizing preflight.

## Current capability boundary

The engine can inspect models and sliced artifacts, run a configured local slicer and interpret saved observations. This distribution cannot contact a printer, read its current state, switch lights, obtain a camera image, confirm the exact hardware nozzle map, send a job or pause, resume or cancel it. No approval phrase enables those operations.

Do not change device mode, operate another application or use an alternate transport as an implicit fallback. Never collect, display, export or persist account credentials, access material, printer identifiers, raw session configuration or camera data.

## Required companion workflow

- Use [local 3D modeling and printing](SKILL.local-3d-printing.md) for source freshness, geometry, 3MF preservation, native slicing, toolpath inspection and review views.
- Read [offline evidence](headless-bambu-evidence.md) to distinguish a saved observation from a current physical fact.
- Use [component inventory](component-inventory.md) for assemblies with additional components. Check stock privately and keep identifying records out of agent requests.
- Keep artifact and toolpath evidence, observed machine state, physical confirmation and the operator's final judgment distinct.

## Authority and approval

A request to prepare, inspect, slice or verify grants no authority to operate the printer. Device access would require separate, fresh authorization for each specific operation. Never reuse approvals or retry automatically. A read, a state change and a print decision have separate scopes.

Changes to geometry, artifact bytes, plate, material, profile, color, orientation, nozzle route, filament mapping, calibration options, supports or layout invalidate affected review evidence. Rebuild that evidence and record the new hash.

## Current workflow

1. **Lock the job contract.** Record the private source location, modification time, byte size and SHA-256, intended printer, plate index and profile, orientation, nozzle assumptions, logical materials and colors, support and brim strategy, functional surfaces, strength requirements and component BOM where relevant.
2. **Prove the artifact and toolpath.** Apply the complete verification ladder. Use isolated native slicing, the exact resulting package, `p3d gcode-report` and `p3d approval-bundle`. Inspect per-volume bed contact, all support paths, warnings, effective settings, tool and material activations, transition overhead and main versus auxiliary time and mass. A successful or warning-free slice alone is insufficient.
3. **Assess saved observations offline.** Where independently available, check that a sanitized summary belongs to the intended printer and job, has current monotonic timestamps, records the required temperatures and covers all relevant routes and trays. Review temperatures against the intended process. Resolve health alerts unambiguously or record the gap. Missing, old or ambiguous evidence cannot confirm present conditions.
4. **Review physical filament evidence.** Record each candidate source by physical unit and slot, material, profile, color, observed remaining value and Auto Refill group. Telemetry cannot prove dryness, exact remaining mass, spool condition, external-spool loading or a protected nozzle route. Obtain specific physical confirmation for every controlling fact that sensors cannot establish.
5. **Present the preflight package.** Show the exact final artifact hash, native approval views, effective settings, estimated time and material, sanitized observations if available, physical checks and every unresolved gap. See [preflight record](preflight-record.md).
6. **Stop before protected operations.** The engine cannot authorize or observe a print. Camera access, exact physical routing, submission, control and post-start first-layer observation are unavailable to the engine. Keep any human observations separate. They cannot enable a missing engine capability.

## Evidence required to reconsider a capability

An interface definition, payload, manifest, ledger or previous result cannot establish a supported transport. Any future integration needs separate review of each claim in order.

1. Supported caller identity and authorization.
2. Direct state evidence and physical confirmation for a harmless, separately approved operation.
3. Separately authorized protected reads and inspection evidence with sanitized records.
4. Exact hardware mapping and immutable binding of the artifact and selection.
5. Explicit submission approval and direct printer-reported start evidence.
6. Independent authorization, outcome evidence and failure recovery for each control operation.

These are review criteria only. No part of this sequence is available as a live workflow here. A capability claim must identify the exact verified versions and hashes and be revalidated after relevant changes.

## Stop conditions

Stop and report the exact gap when a required artifact, hash, toolpath or approval view is missing, when observations are stale, ambiguous or unsafe, when health alerts remain unresolved, when material identity or physical routing is inferred, when plate condition is unknown, or when the task requires device access.

Never claim `ready`, `submitted`, `printing` or `first layer passed` from a render, screenshot, saved state, manifest, successful slice or historical evidence. Report the actual verification completed and all remaining gaps.
