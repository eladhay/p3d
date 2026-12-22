"""Rebuild both views of the synthetic disc and peg from a source checkout."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from p3d.assembly.pipeline import assemble_project  # noqa: E402
from p3d.mesh.io import Part  # noqa: E402
from p3d.mesh.model import Mesh  # noqa: E402
from p3d.threemf.bambu_project import BambuProject  # noqa: E402
from p3d.verify.views import render_view  # noqa: E402
from tests.helpers import write_saved_assembly_3mf  # noqa: E402
from tests.test_recess_seating import domed_peg, moved, puck_with_hole, rot  # noqa: E402


def render_pair(work: Path, output: Path) -> None:
    peg = moved(domed_peg(), rot([0, 1, 0], 90))
    peg = Mesh(peg.vertices - peg.bounds.mean(0), peg.faces)
    saved = {1: np.eye(4), 2: np.eye(4)}
    saved[2][0, 3] = 30
    objects = [
        {"id": i, "parts": [(mesh, np.eye(4), "normal_part", name)],
         "offset": np.zeros(3), "saved": saved[i]}
        for i, mesh, name in [(1, puck_with_hole(), "disc"), (2, peg, "peg")]
    ]
    project = write_saved_assembly_3mf(work / "disc.3mf", objects)
    report = assemble_project(str(project), str(work / "out"), effort="fast")
    if report["status"] != "solved" or not report["accepted"]:
        raise RuntimeError(f"Unexpected assembly verdict {report['status']}")
    poses = {int(key): np.array(value) for key, value in report["poses"].items()}
    model = BambuProject(str(project))
    volumes = sorted((v for v in model.volumes if v.is_model), key=lambda v: v.object_id)
    output.mkdir(parents=True, exist_ok=True)
    for label, positions in [("before", saved), ("after", poses)]:
        parts = [Part(v.name, v.mesh.copy().apply_transform(positions[v.object_id] @ v.component_matrix))
                 for v in volumes]
        image = work / f"assemble-{label}.png"
        render_view(parts, "isometric", str(image), size_px=420, colors=["#90a4ae", "#e53935"])
        with Image.open(image) as rendered:
            # Store only pixels, independent of renderer metadata.
            rgb = rendered.convert("RGB")
            rgb.info.clear()
            rgb.save(output / image.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory() as workspace:
        render_pair(Path(workspace), parser.parse_args().output)


if __name__ == "__main__":
    main()
