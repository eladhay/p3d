# Preflight record

Run `p3d preflight ARTIFACT --out DIRECTORY` to create a non-authorizing report.
Use `p3d preflight --help` to see the optional evidence inputs. Inspect blockers
and unresolved gaps even when the command completes.

- Identify the exact artifact and verify that attached evidence covers that hash.
- Record job intent, orientation, profile, nozzle, plate, materials and process.
- Distinguish geometry verification, actual G-code review and human observations.
  Retain missing, stale or contradictory information as unresolved.
- Compare required component quantities and fit evidence with local stock offline.
- Keep raw captures, credentials and identifying data out of reports. The built-in
  checks cannot recognize every sensitive value.

A different artifact or setup requires new review. No record authorizes device
access or demonstrates a physical print.
