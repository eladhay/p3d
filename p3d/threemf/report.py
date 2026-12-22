#!/usr/bin/env python3
import argparse
import fnmatch
import hashlib
import json
import os
import xml.parsers.expat
import zipfile


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


COUNTED = {"object": "objects", "vertex": "vertices", "triangle": "triangles", "component": "components",
           "item": "build_items"}
CHUNK = 1024 * 1024


def _metrics_parser():
    """A streaming parser counting a model's elements: (feed(chunk, final), counts). No tree is built, so a
    model of millions of triangles is counted in constant memory."""
    counts = {k: 0 for k in COUNTED.values()}
    parser = xml.parsers.expat.ParserCreate(namespace_separator="}")

    def start(tag, attrs):
        key = COUNTED.get(local_name(tag))
        if key:
            counts[key] += 1

    def skipped(text):
        # an entity expat did not expand (external, or undeclared behind an external DTD) would hide what it
        # holds from the counts: an error, as ElementTree reports it
        if text[:1] == "&":
            raise xml.parsers.expat.ExpatError(f"undefined entity {text}: line {parser.ErrorLineNumber}, "
                                               f"column {parser.ErrorColumnNumber}")
    parser.StartElementHandler = start
    parser.DefaultHandlerExpand = skipped
    parser.CharacterDataHandler = lambda text: None   # text (predefined entities included) is not counted
    return parser.Parse, counts


def model_metrics(data):
    feed, counts = _metrics_parser()
    feed(data, True)
    return counts


def inspect(path):
    absolute = os.path.abspath(path)
    stat = os.stat(absolute)
    members = {}
    models = {}
    with zipfile.ZipFile(absolute, "r") as archive:
        bad_member = archive.testzip()
        for info in archive.infolist():
            if info.is_dir():
                continue
            # streamed: a member is hashed and, if a model, counted chunk by chunk, never held whole
            digest = hashlib.sha256()
            model = info.filename.lower().endswith(".model")
            feed, counts = _metrics_parser() if model else (None, None)
            error = None
            with archive.open(info) as handle:
                for chunk in iter(lambda: handle.read(CHUNK), b""):
                    digest.update(chunk)
                    if model and error is None:
                        try:
                            feed(chunk, False)
                        except xml.parsers.expat.ExpatError as e:
                            error = e
            if model and error is None:
                try:
                    feed(b"", True)
                except xml.parsers.expat.ExpatError as e:
                    error = e
            members[info.filename] = {
                "size": info.file_size,
                "compressed_size": info.compress_size,
                "crc32": f"{info.CRC:08x}",
                "sha256": digest.hexdigest(),
            }
            if model:
                models[info.filename] = {"xml_error": str(error)} if error else counts
    return {
        "path": absolute,
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "sha256": sha256_file(absolute),
        "zip_integrity": "ok" if bad_member is None else f"failed:{bad_member}",
        "member_count": len(members),
        "members": members,
        "models": models,
    }


def compare(before, after, allow_metadata):
    before_names = set(before["members"])
    after_names = set(after["members"])
    common = before_names & after_names
    changed = sorted(name for name in common if before["members"][name]["sha256"] != after["members"][name]["sha256"])
    metadata_changed = []
    for name in changed:
        if name.startswith("Metadata/") and not any(fnmatch.fnmatch(name, pattern) for pattern in allow_metadata):
            metadata_changed.append(name)
    metadata_added = sorted(name for name in after_names - before_names if name.startswith("Metadata/"))
    metadata_removed = sorted(name for name in before_names - after_names if name.startswith("Metadata/"))
    return {
        "same_member_set": before_names == after_names,
        "added": sorted(after_names - before_names),
        "removed": sorted(before_names - after_names),
        "changed": changed,
        "unchanged_count": len(common) - len(changed),
        "metadata_changed_unallowed": metadata_changed,
        "metadata_added": metadata_added,
        "metadata_removed": metadata_removed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect and compare 3MF ZIP/XML structure without rewriting it.")
    parser.add_argument("source")
    parser.add_argument("--compare", metavar="OTHER")
    parser.add_argument("--require-same-members", action="store_true")
    parser.add_argument("--require-unchanged-metadata", action="store_true")
    parser.add_argument("--allow-metadata-change", action="append", default=[], metavar="GLOB")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)

    source = inspect(args.source)
    report = {"source": source}
    comparison = None
    if args.compare:
        other = inspect(args.compare)
        comparison = compare(source, other, args.allow_metadata_change)
        report["other"] = other
        report["comparison"] = comparison
    print(json.dumps(report, indent=None if args.compact else 2, sort_keys=True))

    failures = []
    for label, item in (("source", source), ("other", report.get("other"))):
        if item and item["zip_integrity"] != "ok":
            failures.append(f"{label} ZIP integrity failed")
    if args.require_same_members and comparison and not comparison["same_member_set"]:
        failures.append("3MF archive member sets differ")
    if args.require_unchanged_metadata and comparison:
        if comparison["metadata_changed_unallowed"] or comparison["metadata_added"] or comparison["metadata_removed"]:
            failures.append("protected Metadata members differ")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
