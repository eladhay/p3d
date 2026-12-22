#!/usr/bin/env python3
"""Derive Studio's model-free config 3MF from a sliced G-code 3MF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath


MODEL = "3D/3dmodel.model"
MODEL_CONFIG = "Metadata/model_settings.config"
MODEL_CONFIG_RELS = "Metadata/_rels/model_settings.config.rels"
GCODE_RE = re.compile(r"^Metadata/plate_([1-9][0-9]*)\.gcode$")
GCODE_MD5_RE = re.compile(r"^Metadata/plate_([1-9][0-9]*)\.gcode\.md5$")


class Config3MFError(ValueError):
    pass


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    path = PurePosixPath(name)
    if not name or "\\" in name or path.is_absolute() or ".." in path.parts:
        raise Config3MFError(f"unsafe ZIP member path: {name!r}")
    if info.flag_bits & 0x1:
        raise Config3MFError(f"encrypted ZIP member is unsupported: {name}")
    mode = (info.external_attr >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        raise Config3MFError(f"symbolic-link ZIP member is unsupported: {name}")


def inspect_source(archive: zipfile.ZipFile) -> tuple[list[zipfile.ZipInfo], dict[str, bytes], list[int]]:
    infos = archive.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)):
        raise Config3MFError("duplicate ZIP member names are unsupported")
    for info in infos:
        validate_member(info)
    bad = archive.testzip()
    if bad is not None:
        raise Config3MFError(f"ZIP CRC validation failed at {bad}")

    gcode_plates = {int(match.group(1)) for name in names if (match := GCODE_RE.fullmatch(name))}
    md5_plates = {int(match.group(1)) for name in names if (match := GCODE_MD5_RE.fullmatch(name))}
    if not gcode_plates:
        raise Config3MFError("source has no Metadata/plate_N.gcode member")
    if gcode_plates != md5_plates:
        raise Config3MFError("G-code and MD5 plate member sets do not match")
    required = {MODEL, MODEL_CONFIG, MODEL_CONFIG_RELS}
    missing = sorted(required - set(names))
    if missing:
        raise Config3MFError(f"source is missing required member(s): {', '.join(missing)}")

    data = {info.filename: archive.read(info) for info in infos if not info.is_dir()}
    return infos, data, sorted(gcode_plates)


def model_free_xml(data: bytes) -> bytes:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise Config3MFError(f"invalid {MODEL}: {error}") from error
    if local_name(root.tag) != "model":
        raise Config3MFError(f"{MODEL} root is not model")
    children = [local_name(child.tag) for child in root]
    if children.count("resources") != 1 or children.count("build") != 1:
        raise Config3MFError(f"{MODEL} must contain one resources and one build element")
    if any(name not in {"metadata", "resources", "build"} for name in children):
        raise Config3MFError(f"{MODEL} contains an unsupported top-level element")

    text = data.decode("utf-8")
    lines = text.splitlines(keepends=True)
    if not lines or not lines[0].startswith("<?xml version="):
        raise Config3MFError(f"{MODEL} lacks the expected XML declaration")
    root_line = next((index for index, line in enumerate(lines) if line.lstrip().startswith("<model ")), None)
    resources_line = next((index for index, line in enumerate(lines) if line.strip() == "<resources>"), None)
    if root_line is None or resources_line is None:
        raise Config3MFError(f"{MODEL} is not in the expected Studio line-oriented format")
    if any(line.strip().startswith("<metadata ") is False for line in lines[root_line + 1:resources_line]):
        raise Config3MFError(f"{MODEL} has unexpected content before resources")

    root_open = lines[root_line].rstrip("\r\n")
    root_open = re.sub(r'\s+xmlns:p="[^"]*"', "", root_open)
    root_open = re.sub(r'\s+requiredextensions="p"', "", root_open)
    newline = "\r\n" if lines[root_line].endswith("\r\n") else "\n"
    output = "".join(lines[:root_line])
    output += root_open + newline
    output += "".join(lines[root_line + 1:resources_line])
    output += f" <resources>{newline} </resources>{newline} <build/>{newline}</model>{newline}"
    encoded = output.encode("utf-8")

    check = ET.fromstring(encoded)
    resources = next(child for child in check if local_name(child.tag) == "resources")
    build = next(child for child in check if local_name(child.tag) == "build")
    if list(resources) or list(build):
        raise Config3MFError("internal error while removing model geometry")
    if any(local_name(child.tag) == "object" for child in check.iter()):
        raise Config3MFError("internal error: model object survived normalization")
    return encoded


def config_only_model_settings(data: bytes) -> tuple[bytes, int, int, int]:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise Config3MFError(f"invalid {MODEL_CONFIG}: {error}") from error
    if local_name(root.tag) != "config":
        raise Config3MFError(f"{MODEL_CONFIG} root is not config")
    plates = [child for child in root if local_name(child.tag) == "plate"]
    if not plates:
        raise Config3MFError(f"{MODEL_CONFIG} contains no plate")
    gcode_nodes = [node for node in root.iter() if local_name(node.tag) == "metadata" and node.get("key") == "gcode_file"]
    if not gcode_nodes:
        raise Config3MFError(f"{MODEL_CONFIG} contains no gcode_file metadata")

    lines = data.decode("utf-8").splitlines(keepends=True)
    output: list[str] = []
    skipped_depth = 0
    skipped_tag = ""
    removed_objects = 0
    removed_instances = 0
    removed_assemble = 0
    removed_gcode = 0
    for line in lines:
        stripped = line.strip()
        if skipped_depth:
            if stripped.startswith(f"<{skipped_tag}") and not stripped.endswith("/>"):
                skipped_depth += 1
            if stripped.startswith(f"</{skipped_tag}>"):
                skipped_depth -= 1
            continue
        top_level_object = stripped.startswith("<object ") and line.startswith("  ") and not line.startswith("    ")
        if top_level_object:
            skipped_depth, skipped_tag, removed_objects = 1, "object", removed_objects + 1
            continue
        if stripped == "<model_instance>":
            skipped_depth, skipped_tag, removed_instances = 1, "model_instance", removed_instances + 1
            continue
        if stripped == "<assemble>":
            skipped_depth, skipped_tag, removed_assemble = 1, "assemble", removed_assemble + 1
            continue
        if stripped.startswith("<metadata ") and stripped.endswith("/>"):
            try:
                node = ET.fromstring(stripped)
            except ET.ParseError as error:
                raise Config3MFError(f"invalid metadata line in {MODEL_CONFIG}: {error}") from error
            if node.get("key") == "gcode_file":
                removed_gcode += 1
                continue
        output.append(line)
    if skipped_depth:
        raise Config3MFError(f"unterminated {skipped_tag} block in {MODEL_CONFIG}")
    if removed_gcode != len(gcode_nodes):
        raise Config3MFError(f"could not remove every gcode_file line from {MODEL_CONFIG}")

    encoded = "".join(output).encode("utf-8")
    check = ET.fromstring(encoded)
    allowed_top = {"plate"}
    if any(local_name(child.tag) not in allowed_top for child in check):
        raise Config3MFError("internal error: model-only data survived model settings normalization")
    for plate in check:
        if any(local_name(child.tag) != "metadata" for child in plate):
            raise Config3MFError("internal error: non-metadata plate data survived normalization")
    if any(node.get("key") == "gcode_file" for node in check.iter() if local_name(node.tag) == "metadata"):
        raise Config3MFError("internal error: gcode_file survived normalization")
    return encoded, removed_gcode, removed_objects, removed_instances + removed_assemble


def copy_info(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    clone = zipfile.ZipInfo(info.filename, date_time=info.date_time)
    clone.compress_type = info.compress_type
    clone.comment = info.comment
    clone.extra = info.extra
    clone.create_system = info.create_system
    clone.create_version = info.create_version
    clone.extract_version = info.extract_version
    clone.reserved = info.reserved
    clone.flag_bits = info.flag_bits & ~0x1
    clone.volume = info.volume
    clone.internal_attr = info.internal_attr
    clone.external_attr = info.external_attr
    return clone


def removed_member(name: str) -> bool:
    return bool(
        GCODE_RE.fullmatch(name)
        or GCODE_MD5_RE.fullmatch(name)
        or name == MODEL_CONFIG_RELS
        or name.startswith("3D/Objects/")
        or name == "3D/_rels/3dmodel.model.rels"
    )


def verify_output(path: Path, source_data: dict[str, bytes], removed: set[str]) -> dict:
    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise Config3MFError("output contains duplicate members")
        if archive.testzip() is not None:
            raise Config3MFError("output ZIP CRC validation failed")
        if any(GCODE_RE.fullmatch(name) or GCODE_MD5_RE.fullmatch(name) for name in names):
            raise Config3MFError("output still contains G-code")
        forbidden = {MODEL_CONFIG_RELS, "3D/_rels/3dmodel.model.rels"}
        if forbidden & set(names) or any(name.startswith("3D/Objects/") for name in names):
            raise Config3MFError("output still contains model/G-code relationship data")
        out_data = {info.filename: archive.read(info) for info in infos if not info.is_dir()}

    for name, data in source_data.items():
        if name in removed or name in {MODEL, MODEL_CONFIG}:
            continue
        if out_data.get(name) != data:
            raise Config3MFError(f"unrelated member changed: {name}")
    model_free_xml(out_data[MODEL])
    normalized, _, _, _ = config_only_model_settings_for_verification(out_data[MODEL_CONFIG])
    if normalized != out_data[MODEL_CONFIG]:
        raise Config3MFError("output model settings are not normalized")
    return {
        "member_count": len(out_data),
        "model_sha256": sha256_bytes(out_data[MODEL]),
        "model_settings_sha256": sha256_bytes(out_data[MODEL_CONFIG]),
    }


def config_only_model_settings_for_verification(data: bytes) -> tuple[bytes, int, int, int]:
    root = ET.fromstring(data)
    if local_name(root.tag) != "config" or not list(root):
        raise Config3MFError("output model settings are invalid")
    if any(local_name(child.tag) != "plate" for child in root):
        raise Config3MFError("output model settings contain model-only top-level data")
    if any(local_name(child.tag) != "metadata" for plate in root for child in plate):
        raise Config3MFError("output model settings contain model instance data")
    if any(node.get("key") == "gcode_file" for node in root.iter() if local_name(node.tag) == "metadata"):
        raise Config3MFError("output model settings contain gcode_file")
    return data, 0, 0, 0


def derive(source: Path, output: Path) -> dict:
    source = source.resolve()
    output = output.absolute()
    if not source.is_file():
        raise Config3MFError(f"source is not a regular file: {source}")
    if output.exists():
        raise Config3MFError(f"output already exists: {output}")
    if source == output:
        raise Config3MFError("source and output must differ")
    if not output.parent.is_dir():
        raise Config3MFError(f"output parent does not exist: {output.parent}")

    with zipfile.ZipFile(source, "r") as archive:
        infos, source_data, plates = inspect_source(archive)
        normalized_model = model_free_xml(source_data[MODEL])
        normalized_settings, removed_gcode, removed_objects, removed_model_blocks = config_only_model_settings(source_data[MODEL_CONFIG])

        removed = {info.filename for info in infos if removed_member(info.filename)}
        descriptor = None
        try:
            descriptor = os.open(output.parent, os.O_RDONLY)
            handle = tempfile.NamedTemporaryFile(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False)
            temporary = Path(handle.name)
            handle.close()
            os.chmod(temporary, 0o600)
            try:
                with zipfile.ZipFile(temporary, "w", allowZip64=True) as target:
                    for info in infos:
                        if info.filename in removed:
                            continue
                        if info.is_dir():
                            target.writestr(copy_info(info), b"")
                            continue
                        data = source_data[info.filename]
                        if info.filename == MODEL:
                            data = normalized_model
                        elif info.filename == MODEL_CONFIG:
                            data = normalized_settings
                        target.writestr(copy_info(info), data)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.link(temporary, output)
                temporary.unlink()
                os.fsync(descriptor)
            except FileExistsError as error:
                temporary.unlink(missing_ok=True)
                raise Config3MFError(f"output already exists: {output}") from error
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
        finally:
            if descriptor is not None:
                os.close(descriptor)

    verification = verify_output(output, source_data, removed)
    return {
        "schema_version": 1,
        "source_sha256": sha256_file(source),
        "output_sha256": sha256_file(output),
        "plate_indices": plates,
        "removed_member_count": len(removed),
        "removed_gcode_metadata_count": removed_gcode,
        "removed_model_object_count": removed_objects,
        "removed_model_block_count": removed_model_blocks,
        **verification,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Derive the model-free, G-code-free config archive used by Bambu Studio print submission."
    )
    parser.add_argument("source", type=Path, help="sliced G-code 3MF")
    parser.add_argument("output", type=Path, help="new config 3MF (must not exist)")
    args = parser.parse_args(argv)
    try:
        result = derive(args.source, args.output)
    except (Config3MFError, OSError, zipfile.BadZipFile, UnicodeError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
