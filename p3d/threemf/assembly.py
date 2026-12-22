#!/usr/bin/env python3
"""Report Bambu 3MF object bounds and saved assembly-pose clues."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import posixpath
import statistics
import sys
from typing import Optional
import xml.etree.ElementTree as ET
import zipfile


IDENTITY_3X3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
IDENTITY_12 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
PROD_PATH = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"


def local_name(value: str) -> str:
    return value.rsplit("}", 1)[-1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_numbers(value: Optional[str], expected: int, default: list[float]) -> list[float]:
    if not value:
        return default.copy()
    numbers = [float(item) for item in value.split()]
    if len(numbers) != expected:
        raise ValueError(f"expected {expected} numbers, found {len(numbers)} in {value!r}")
    return numbers


def children(node: ET.Element, name: str) -> list[ET.Element]:
    return [item for item in list(node) if local_name(item.tag) == name]


def child(node: ET.Element, name: str) -> Optional[ET.Element]:
    for item in list(node):
        if local_name(item.tag) == name:
            return item
    return None


def matrix_from_3mf(values: list[float]) -> list[list[float]]:
    return [
        [values[0], values[1], values[2], 0.0],
        [values[3], values[4], values[5], 0.0],
        [values[6], values[7], values[8], 0.0],
        [values[9], values[10], values[11], 1.0],
    ]


def matrix_multiply(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [
        [sum(left[row][k] * right[k][column] for k in range(4)) for column in range(4)]
        for row in range(4)
    ]


def transform_point(point: tuple[float, float, float], matrix: list[list[float]]) -> tuple[float, float, float]:
    x, y, z = point
    vector = [x, y, z, 1.0]
    result = [sum(vector[k] * matrix[k][column] for k in range(4)) for column in range(4)]
    return result[0], result[1], result[2]


class Package:
    def __init__(self, source: Path):
        self.source = source.resolve()
        self.archive: Optional[zipfile.ZipFile] = None
        if self.source.is_dir():
            self.kind = "directory"
        else:
            self.kind = "3mf"
            self.archive = zipfile.ZipFile(self.source, "r")

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()

    def names(self) -> list[str]:
        if self.archive is not None:
            return [item.filename for item in self.archive.infolist() if not item.is_dir()]
        return [str(path.relative_to(self.source)).replace(os.sep, "/") for path in self.source.rglob("*") if path.is_file()]

    def read(self, member: str) -> bytes:
        normalized = posixpath.normpath(member.lstrip("/"))
        if self.archive is not None:
            return self.archive.read(normalized)
        return (self.source / Path(normalized)).read_bytes()

    def source_report(self) -> dict[str, object]:
        stat = self.source.stat()
        report: dict[str, object] = {
            "path": str(self.source),
            "kind": self.kind,
            "modified_ns": stat.st_mtime_ns,
        }
        if self.source.is_file():
            report["size_bytes"] = stat.st_size
            report["sha256"] = sha256_file(self.source)
        return report


class ModelResolver:
    def __init__(self, package: Package):
        self.package = package
        self.roots: dict[str, ET.Element] = {}
        self.objects: dict[str, dict[int, ET.Element]] = {}

    def root(self, member: str) -> ET.Element:
        member = posixpath.normpath(member.lstrip("/"))
        if member not in self.roots:
            root = ET.fromstring(self.package.read(member))
            unit = root.attrib.get("unit", "millimeter")
            if unit != "millimeter":                # the report's coordinates are millimetres as stored
                raise ValueError(f"unsupported layout: {member} is in unit {unit!r}")
            self.roots[member] = root
            resources = child(root, "resources")
            index: dict[int, ET.Element] = {}
            if resources is not None:
                for node in children(resources, "object"):
                    index[int(node.attrib["id"])] = node
            self.objects[member] = index
        return self.roots[member]

    def object_geometry(
        self,
        member: str,
        object_id: int,
        inherited: list[list[float]],
        stack: tuple[tuple[str, int], ...] = (),
    ) -> tuple[list[tuple[float, float, float]], int, list[dict[str, object]]]:
        member = posixpath.normpath(member.lstrip("/"))
        key = (member, object_id)
        if key in stack:
            raise ValueError(f"recursive 3MF component reference at {member} object {object_id}")
        self.root(member)
        node = self.objects[member].get(object_id)
        if node is None:
            raise ValueError(f"object {object_id} not found in {member}")

        vertices: list[tuple[float, float, float]] = []
        triangle_count = 0
        sources: list[dict[str, object]] = []
        mesh = child(node, "mesh")
        if mesh is not None:
            vertices_node = child(mesh, "vertices")
            if vertices_node is not None:
                for vertex in children(vertices_node, "vertex"):
                    point = (
                        float(vertex.attrib["x"]),
                        float(vertex.attrib["y"]),
                        float(vertex.attrib["z"]),
                    )
                    vertices.append(transform_point(point, inherited))
            triangles_node = child(mesh, "triangles")
            if triangles_node is not None:
                triangle_count += len(children(triangles_node, "triangle"))
            sources.append({"path": member, "object_id": object_id})

        components = child(node, "components")
        if components is not None:
            for component in children(components, "component"):
                target_object = int(component.attrib["objectid"])
                raw_path = component.attrib.get(PROD_PATH)
                if raw_path:
                    target_member = posixpath.normpath(raw_path.lstrip("/"))
                else:
                    target_member = member
                component_matrix = matrix_from_3mf(
                    parse_numbers(component.attrib.get("transform"), 12, IDENTITY_12)
                )
                child_matrix = matrix_multiply(component_matrix, inherited)
                child_vertices, child_triangles, child_sources = self.object_geometry(
                    target_member,
                    target_object,
                    child_matrix,
                    stack + (key,),
                )
                vertices.extend(child_vertices)
                triangle_count += child_triangles
                sources.extend(child_sources)
        return vertices, triangle_count, sources


def metadata_values(node: Optional[ET.Element]) -> dict[str, str]:
    if node is None:
        return {}
    result = {}
    for item in children(node, "metadata"):
        key = item.attrib.get("key")
        if key is not None:
            result[key] = item.attrib.get("value", "")
    return result


def near_identity_rotation(transform: list[float], tolerance: float) -> bool:
    rotation = transform[:9]
    return max(abs(actual - expected) for actual, expected in zip(rotation, IDENTITY_3X3)) <= tolerance


def analyze(source: Path, tolerance: float) -> dict[str, object]:
    package = Package(source)
    try:
        names = package.names()
        name_lookup = {name.lower(): name for name in names}
        root_member = name_lookup.get("3d/3dmodel.model")
        if root_member is None:
            candidates = [name for name in names if name.lower().endswith("3dmodel.model")]
            if not candidates:
                raise ValueError("3D/3dmodel.model not found")
            root_member = candidates[0]

        resolver = ModelResolver(package)
        model_root = resolver.root(root_member)
        resources = child(model_root, "resources")
        if resources is None:
            raise ValueError("3MF resources section not found")

        build = child(model_root, "build")
        # build items keyed by (member, object id): a production-extension item's p:path names the member that
        # holds its object, and ids are only unique within a member
        build_items: dict[tuple[str, int], list[float]] = {}
        top_ids: list[tuple[str, int]] = []
        if build is not None:
            for item in children(build, "item"):
                raw_path = item.attrib.get(PROD_PATH)
                key = (posixpath.normpath(raw_path.lstrip("/")) if raw_path else root_member,
                       int(item.attrib["objectid"]))
                if key not in build_items:
                    top_ids.append(key)
                    build_items[key] = parse_numbers(item.attrib.get("transform"), 12, IDENTITY_12)
        if not top_ids:
            top_ids = [(root_member, int(node.attrib["id"])) for node in children(resources, "object")]

        settings_member = name_lookup.get("metadata/model_settings.config")
        settings_objects: dict[int, ET.Element] = {}
        saved_assembly: dict[int, dict[str, list[float]]] = {}
        if settings_member is not None:
            settings_root = ET.fromstring(package.read(settings_member))
            for node in children(settings_root, "object"):
                settings_objects[int(node.attrib["id"])] = node
            assemble = child(settings_root, "assemble")
            if assemble is not None:
                for item in children(assemble, "assemble_item"):
                    if "instance_id" not in item.attrib:
                        continue
                    object_id = int(item.attrib["object_id"])
                    saved_assembly[object_id] = {
                        "transform": parse_numbers(item.attrib.get("transform"), 12, IDENTITY_12),
                        "offset": parse_numbers(item.attrib.get("offset"), 3, [0.0, 0.0, 0.0]),
                    }

        identity_matrix = matrix_from_3mf(IDENTITY_12)
        records = []
        deltas: list[list[float]] = []
        centered_count = 0
        identity_rotation_count = 0
        for member, object_id in top_ids:
            vertices, triangle_count, source_objects = resolver.object_geometry(
                member, object_id, identity_matrix
            )
            if not vertices:
                continue
            minimum = [min(point[axis] for point in vertices) for axis in range(3)]
            maximum = [max(point[axis] for point in vertices) for axis in range(3)]
            center = [(minimum[axis] + maximum[axis]) / 2.0 for axis in range(3)]
            extents = [maximum[axis] - minimum[axis] for axis in range(3)]
            centered = max(abs(value) for value in center) <= tolerance
            centered_count += int(centered)

            # Studio's settings number the root member's objects only
            settings_node = settings_objects.get(object_id) if member == root_member else None
            metadata = metadata_values(settings_node)
            assembly = saved_assembly.get(object_id) if member == root_member else None
            record: dict[str, object] = {
                "top_object_id": object_id,
                "name": metadata.get("name"),
                "extruder": int(metadata["extruder"]) if metadata.get("extruder", "").isdigit() else metadata.get("extruder"),
                "vertices": len(vertices),
                "triangles": triangle_count,
                "bounds_mm": [minimum, maximum],
                "extents_mm": extents,
                "bbox_center_mm": center,
                "bbox_centered_about_origin": centered,
                "mesh_sources": source_objects,
            }
            build_transform = build_items.get((member, object_id))
            if build_transform is not None:
                record["build_transform"] = build_transform
                record["build_translation_mm"] = build_transform[9:12]
            if assembly is not None:
                transform = assembly["transform"]
                offset = assembly["offset"]
                delta = [transform[9 + axis] - offset[axis] for axis in range(3)]
                identity_rotation = near_identity_rotation(transform, tolerance)
                identity_rotation_count += int(identity_rotation)
                deltas.append(delta)
                record["saved_assembly_transform"] = transform
                record["saved_offset_mm"] = offset
                record["transform_minus_offset_mm"] = delta
                record["saved_assembly_rotation_near_identity"] = identity_rotation
            records.append(record)

        record_count = len(records)
        every_object_has_saved_pose = record_count > 0 and len(deltas) == record_count
        common_delta = None
        maximum_delta_deviation = None
        constant_delta = False
        if deltas:
            mean_delta = [statistics.fmean(item[axis] for item in deltas) for axis in range(3)]
            maximum_delta_deviation = max(
                abs(item[axis] - mean_delta[axis]) for item in deltas for axis in range(3)
            )
            constant_delta = every_object_has_saved_pose and maximum_delta_deviation <= tolerance
            if constant_delta:
                common_delta = mean_delta

        all_centered = record_count > 0 and centered_count == record_count
        all_identity_rotations = (
            every_object_has_saved_pose and identity_rotation_count == record_count
        )
        coherent = all_centered and all_identity_rotations and constant_delta
        if coherent:
            interpretation = (
                "Strong rest-pose candidate: use saved offsets as the first assembly pose, "
                "then verify connectors, mating surfaces, contact graph, views, and sliced layers."
            )
        elif not saved_assembly:
            interpretation = "No Bambu saved assembly instances were found; solve geometry from connectors and mating surfaces."
        else:
            interpretation = (
                "Saved assembly data is not a coherent offset-only rest-pose candidate; "
                "treat it as an exploded/display clue and solve geometry from constraints."
            )

        return {
            "source": package.source_report(),
            "tolerance_mm": tolerance,
            "summary": {
                "top_level_object_count": record_count,
                "saved_assembly_instance_count": len(deltas),
                "bbox_centered_object_count": centered_count,
                "identity_saved_rotation_count": identity_rotation_count,
                "every_object_has_saved_pose": every_object_has_saved_pose,
                "all_meshes_bbox_centered_about_origin": all_centered,
                "all_saved_assembly_rotations_near_identity": all_identity_rotations,
                "constant_transform_minus_offset": constant_delta,
                "common_transform_minus_offset_mm": common_delta,
                "maximum_transform_minus_offset_deviation_mm": maximum_delta_deviation,
                "saved_offsets_form_coherent_rest_pose_candidate": coherent,
                "interpretation": interpretation,
            },
            "objects": records,
        }
    finally:
        package.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Bambu 3MF bounds and test whether saved offsets form a coherent pose candidate."
    )
    parser.add_argument("source", type=Path, help="Bambu .3mf file or extracted 3MF directory")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="millimeter/matrix comparison tolerance")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--require-coherent-saved-offsets", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = analyze(args.source, args.tolerance)
    except (OSError, KeyError, ValueError, ET.ParseError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=None if args.compact else 2, ensure_ascii=False, sort_keys=True))
    if args.require_coherent_saved_offsets:
        if not report["summary"]["saved_offsets_form_coherent_rest_pose_candidate"]:
            print("ERROR: saved offsets are not a coherent rest-pose candidate", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
