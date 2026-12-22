# Component inventory

`p3d inventory list` starts empty. Supply a JSON file with `--file` for local
stock. Keep it outside the package, source checkout and any agent workspace.
Only edit a private copy. The sample in `p3d/inventory/example.json` is fictional.

## Try the lifecycle

From a directory containing a fresh copy named `demo.json`, run the following.

```sh
p3d inventory list --file demo.json
p3d inventory receive --file demo.json --id DEMO-SPACER --quantity 6
p3d inventory measure --file demo.json --id DEMO-SPACER --data '{"od_mm":[5.97,6.01]}'
p3d inventory reserve --file demo.json --id DEMO-SPACER --quantity 2
p3d inventory consume --file demo.json --id DEMO-SPACER --quantity 2
p3d inventory list --file demo.json
```

The sample starts with a shipped spacer, a delivered pin with label evidence and a
provisional gauge. After these steps, four spacers remain available. To load the
fictional example with Python, use `from p3d.inventory.store import Inventory, EXAMPLE`
and `Inventory.load(EXAMPLE)`. Save a private copy with `save("demo.json")` only in a
fresh directory. Saving to an existing private file replaces it.

## Stock and fit

A stock file has one top-level `items` array. Give each entry a unique `id`,
`category` and `description`. Keep three questions separate.

- What is the procurement state? `ordered` and `shipped` indicate no verified stock.
- What quantity is available? Confirm the total received on delivery. Subtract
  consumed and reserved units. Exclude provisional, discrepant and quarantined stock.
- What has been verified? A label alone cannot establish fit. Record the critical
  dimensions and uncertainty. Use `--function-checked` only after an actual check.

For a bill of materials, create a JSON array such as
`[{"id":"DEMO-SPACER","required_quantity":2,"fit_critical":true}]` in `bom.json`.
Run `p3d inventory check-bom --file demo.json --bom bom.json` to check combined
demand for repeated items. Review the reported blockers. A successful check
confirms stock counts and evidence categories only. Compare actual measurements
against the design tolerances separately. Reserve before use and record consumption
after assembly, including any units that were lost or damaged.

## State model

Before designing around a component, promising an assembled result, selecting a consumable or assessing current stock, check three independent claims.

| Claim | Fields and meaning |
| --- | --- |
| Procurement | `procurement` records `ordered`, `shipped`, `delivered`, `discrepancy` or `user_reported`. Keep provisional information explicit. |
| Stock | Track `ordered_quantity`, `received_quantity`, `reserved_quantity` and `consumed_quantity`. Available stock depends on the delivered total less consumption and reservations. |
| Use evidence | `use_evidence` records `listing_only`, `label_verified`, `physically_measured`, `function_checked` or `quarantined`. Use `measured` and `open_verification` to preserve the actual observations and remaining questions. |

A provisional report makes an item discoverable. It cannot support a reservation or a claim about fit, function or safety. Reconfirm the properties that matter to the actual project when it needs the item. Avoid advance inventory work for unrelated components.

Delivery confirms arrival only. Check remaining quantity, condition, dimensions, chemistry, electrical ratings and fitness for the intended use separately. Only measured or function-checked evidence can anchor a fit-critical interface. Verification must cover the actual controlling feature. A status flag cannot establish safe use.

## Intake and reconciliation

1. Reconcile the relevant options, lots and quantities using private records. Distinguish a repeated update from a new item. Deduplicate by item and selected variant before counting. Keep workshop stock separate from unrelated items or personal reserves. Never copy identifying records into the package or the optional model workspace.
2. Give each variant a stable ID and record only useful technical details. Identify the selected option, quantity, lot, state and matching evidence. Keep identifying supplier, delivery, transaction and tracking data out of the inventory used for design.
3. Match incoming items to their IDs. Record the total received, mark discrepancies and quarantine damaged or mismatched parts. Label storage bins where useful. For large assortments use labeled sub-bag counts and representative spot checks unless a discrepancy warrants a full count.
4. Measure representative fit-critical parts with suitable calibrated tools. Record the observed range, units, tool, uncertainty and date. A nominal catalog dimension is still listing evidence. Keep the intended inequality clear, especially for clearance, interference and maximum envelopes.
5. Before freezing a design, build a BOM containing stable ID, required quantity, measured interface dimensions, orientation or polarity where relevant and allowed substitutions. Check the sum of repeated demands. Reserve verified stock before committing it to an assembly.
6. After assembly, record installed, damaged, lost or scrapped quantities. Release unused reservations in the private ledger and reconcile the totals. Record repeatable fit or installation feedback without turning one model's measurements into a general rule.

The `receive` action sets the total received quantity for that entry. It does not increment a running count. The `consume` action reduces the reserved quantity by the number consumed, down to zero. Check the physical count before consuming stock. Releasing a remaining reservation without consuming material requires a separate ledger correction. Never enter a negative reservation or fictitious consumption to release it.

## Component verification checklist

Use these checks selectively. The categories are generic and make no claim about which parts or tools are available.

| Component | Verify before relying on it |
| --- | --- |
| Bearings | Count, inner and outer diameters, width, seal type, smoothness and play. Design shoulders, axle fit, capture, service access and the load path from measured dimensions. A stated precision grade alone cannot establish performance. |
| Springs | Counts by size, wire diameter, outside diameter, free length, coil count, end form, usable travel and spring rate where needed. Model preload, maximum safe compression, buckling clearance, retention and the entire motion envelope. Do not infer rate from appearance. |
| Threaded inserts | Counts by size, thread, outer diameters, length, taper, knurl, installation method and pilot geometry in the intended printed material. Include lead-in, wall thickness and pull-out resistance. |
| Screws | Thread, pitch, length convention, head diameter and height, shank, drive size, tool clearance, material, coating and strength class. Allow assembly access and replacement. The thread designation alone cannot set every hole dimension. |
| Magnets | Size distribution, thickness, type, grade, coating, chips, polarity, pull behavior and retention. Confirm polarity before installation. Use controlled clearance and positive mechanical capture when ejection matters. Evaluate the entire joint before relying on adhesive. |
| Lighting and electronics | Contents, dimensions, connectors, wire lengths, voltage, current, power, polarity, pinout, controller behavior, insulation, temperature, strain relief, mounting and service access. Verify suitability for an enclosure. Do not infer the supply or lamp technology from a description alone. |
| Boards and modules | Exact model, logic and supply voltages, power connector, required inputs and outputs, compatible cables and modules, damage and a functional check. |
| Adhesives | Chemistry, formula, remaining amount, open time, cure conditions, shelf life, label and safety data sheet. Match the actual plastic, coating, metal or electronics. Consider fumes, blooming, solvent attack, gap behavior, temperature and future disassembly. |
| Solder and tools | Alloy, lead content, flux, remaining amount, temperature requirements, safety data and handling precautions. Verify the tool supply, power, temperature control, tip, stand and cable condition. Use appropriate ventilation, eye protection, heat-safe handling and hand washing. Never assume the alloy is lead-free. |
| Hot-melt tools and sticks | Supply rating, power, temperature control, nozzle and stand condition, compatible stick diameter, length, chemistry, temperature class, remaining amount, color and substrate compatibility. |
| Tapes and ties | Remaining quantity, width, length, material, backing, adhesive condition, strength, surface compatibility, temperature and UV suitability. For electrical uses, verify voltage and temperature ratings and certification. |
| Test equipment | Required functions and ranges, measurement category, voltage rating, fuse, battery and probe condition, and a known-reference check. |
| Protective equipment | Check condition, fit, coverage, markings and rating for the specific operation. Include lens and side coverage for eye protection. Ownership alone cannot establish protection. |

For provisional tools and consumables, verify current availability and the properties controlling the project. A broad category name cannot establish a safety rating. Prefer learning from intended parts. When an interface-only test could materially reduce risk or waste, explain what it would establish and obtain approval before adding any print.
