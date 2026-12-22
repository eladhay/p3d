# A peg stored on its side

The assembly view in a saved 3MF can be a convenient layout for inspecting individual
parts. This example tests whether p3d can find a seat when the saved pose gives it
the wrong position and orientation.

| Saved layout | Result of the placement search |
| --- | --- |
| ![The red peg lies beside the disc](images/assemble-before.png) | ![The peg sits upright in the blind hole](images/assemble-after.png) |

## Reproduce the example

Use an installed source checkout, including its tests. Run these commands at the repository root.

```sh
python docs/images/make_readme_images.py --output work/demo
python -m unittest tests.test_recess_seating.LooseSeatingTests
python -m unittest tests.test_release_references tests.test_release_attachments
```

The first command creates a temporary project, reads it back, runs the fast placement
search and writes `assemble-before.png` and `assemble-after.png` under `work/demo/`.
The generator stops unless the solver accepts the result as `solved`. The temporary
project and report are removed when the command finishes. The images use independent
framing. Compare dimensions in the geometry tests instead of measuring screen pixels.

The [generator](images/make_readme_images.py) uses original surfaces of revolution
from [the fixture code](../tests/test_recess_seating.py). The grey disc is 24 mm
across and 8 mm tall. Its blind hole is 5 mm across and 3 mm deep. The red peg has
a 4.9 mm diameter, a 3 mm straight section and a hemispherical cap. Its axis starts
horizontal, with its centre 30 mm to one side. The solver should turn the flat end
toward the pocket floor and leave the dome exposed.

## What the tests check

The seating test also tilts the disc, so a solver that always points the peg along
the global vertical axis would fail. It checks the final orientation, seating depth,
protrusion and lack of outstanding placement questions. A separate set of generated
attachment graphs checks that a weak joint names the other parts whose positions
depend on it.

The 0.1 mm diameter difference is a geometric input to this example. Material,
process variation and working clearances require separate validation. The demo
does no slicing, printer communication or physical fit testing. See the
[assembly guide](ASSEMBLY.md) for the meaning of each verdict and the
[regression plan](ROADMAP.md) for current limitations.
