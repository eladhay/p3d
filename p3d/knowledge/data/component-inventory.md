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
