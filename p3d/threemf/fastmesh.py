"""Memory-lean 3MF mesh reader for very large projects (millions of triangles).

The generic reader builds an ElementTree of every member; a 60 MB Bambu object file then needs gigabytes.
This reads one member at a time, slices each ``<object>`` block with byte searches, and converts vertex /
triangle attributes straight into numpy arrays. Only core-spec attributes are used (x/y/z, v1/v2/v3).
The common attribute order is matched in one pass; an object whose elements use another order (or extra
attributes in between) falls back to one pass per named attribute, so XML attribute order never matters.
"""

from __future__ import annotations

import re
import zipfile
from typing import Iterator

import numpy as np

from ..mesh.model import Mesh

# any namespace prefix (``<m:object>``), either quote, spaces around ``=``
OBJ_START = re.compile(rb'<(?:[\w.-]+:)?object\b[^>]*?\bid\s*=\s*["\'](\d+)["\'][^>]*>')
OPEN = re.compile(rb'<([\w.-]+:)?(vertices|triangles|components)\b')
VERTEX = re.compile(rb'<vertex\s+x="([^"]+)"\s+y="([^"]+)"\s+z="([^"]+)"')
TRIANGLE = re.compile(rb'<triangle\s+v1="(\d+)"\s+v2="(\d+)"\s+v3="(\d+)"')


def _attr_re(tag: bytes, name: bytes) -> re.Pattern:
    """One named attribute of every ``<tag ...>`` element, under any namespace prefix, wherever it sits among the
    others."""
    return re.compile(rb'<(?:[\w.-]+:)?' + tag + rb'\s(?:[^>]*?\s)?' + name + rb'\s*=\s*["\']([^"\']*)["\']')


VERTEX_ATTRS = [_attr_re(b"vertex", n) for n in (b"x", b"y", b"z")]
TRIANGLE_ATTRS = [_attr_re(b"triangle", n) for n in (b"v1", b"v2", b"v3")]
# each element's own prefix: a container and its children may use different aliases of the core namespace
PREFIXED = {tag: re.compile(rb'<[\w.-]+:' + tag + rb'\b') for tag in (b"vertex", b"triangle")}
CLOSE = {tag: re.compile(rb'</(?:[\w.-]+:)?' + tag + rb'\s*>') for tag in (b"vertices", b"triangles")}


def _elements(block: bytes, start: int, end: int, tag: bytes, fast: re.Pattern, attrs: list, dtype) -> np.ndarray:
    """(n, 3) array of the named attributes of every ``<tag>`` element between ``start`` and ``end``."""
    if start < 0 or end < 0:
        return np.zeros((0, 3), dtype=dtype)
    # every <tag element, not the <tags container ('<triangle' prefixes '<triangles'; '<vertex' does not '<vertices'),
    # and every prefixed one
    count = (block.count(b"<" + tag, start, end) - block.count(b"<" + tag + b"s", start, end)
             + len(PREFIXED[tag].findall(block, start, end)))
    rows = fast.findall(block, start, end)
    if len(rows) == count:
        return np.array(rows, dtype=dtype).reshape(-1, 3)
    del rows
    cols = [pattern.findall(block, start, end) for pattern in attrs]
    if any(len(col) != count for col in cols):
        raise ValueError(f"{count} <{tag.decode()}> elements but {[len(c) for c in cols]} coordinate attributes")
    return np.array(cols, dtype=dtype).T.copy()


# the root start tag to its real end: a quoted attribute value may hold a '>'
MODEL_TAG = re.compile(rb'<(?:[\w.-]+:)?model\b(?:[^>"\']|"[^"]*"|\'[^\']*\')*>')
ATTR = re.compile(rb'([\w.:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
# what may come before the root element: whitespace, a byte-order mark, the XML declaration and other processing
# instructions, comments and a doctype
PROLOG = re.compile(rb'(?:\s+|\xef\xbb\xbf|<\?.*?\?>|<!--.*?-->'
                    # a doctype, its quoted ids and its [internal subset] (declarations and comments) whole
                    rb'|<!(?!--)(?:[^>\["\']|"[^"]*"|\'[^\']*\'|\[(?:[^\]"\'<]|"[^"]*"|\'[^\']*\'|<!--.*?-->'
                    rb'|<(?:[^>"\']|"[^"]*"|\'[^\']*\')*>)*\])*>)*', re.S)


def _root_start(data: bytes) -> int:
    """Where the root element's start tag begins: past the prolog, so a commented-out ``<model>`` is not it."""
    return PROLOG.match(data).end()


def check_unit(data: bytes, member: str) -> None:
    """Refuse a model member whose ``unit`` is not millimetres: its coordinates would be read as millimetres (an
    inch model at 1/25.4 of its size), and the preview writer keeps the source's members as they are. The unit is
    the ``unit`` attribute of the root ``<model>`` start tag (past comments and processing instructions), however
    many namespaces it declares first and whatever its other attributes' values hold."""
    tag = MODEL_TAG.match(data, _root_start(data))
    if tag is None:
        raise ValueError(f"unsupported layout: {member} has no <model> root element where one was expected")
    attrs = {m.group(1): m.group(2) if m.group(2) is not None else m.group(3) for m in ATTR.finditer(tag.group(0))}
    unit = attrs.get(b"unit", b"millimeter").decode("utf-8", "replace")
    if unit != "millimeter":
        raise ValueError(f"unsupported layout: {member} is in unit {unit!r}; only millimetre models are read")


def _close(block: bytes, tag: bytes, start: int) -> int:
    """Where the ``tag`` container opened at ``start`` closes, under any prefix (-1: not found)."""
    if start < 0:
        return -1
    m = CLOSE[tag].search(block, start)
    return m.start() if m else -1


COMMENT = re.compile(rb'<!--.*?-->|<!\[CDATA\[.*?\]\]>', re.S)


def _blank_comments(data: bytes) -> bytes:
    """``data`` with every comment and CDATA section blanked to spaces of the same length (offsets unchanged)."""
    return COMMENT.sub(lambda m: b" " * len(m.group(0)), data)


def _block_meshes(data: bytes, nested: set | None = None) -> Iterator[tuple[int, Mesh]]:
    """(id, mesh) of every mesh object in a model member; the ids of objects made of components instead go in
    ``nested``."""
    if b"<!--" in data or b"<![CDATA[" in data:
        data = _blank_comments(data)        # a comment naming <vertices> or <object> is not one
    root = _root_start(data)
    if b"<!" in data[:root]:
        data = b" " * root + data[root:]    # nor is an <object> in a doctype's entity text
    starts = [(m.start(), int(m.group(1))) for m in OBJ_START.finditer(data)]
    for i, (pos, oid) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(data)
        block = data[pos:end]
        found = {m.group(2): (m.start(), m.group(1) or b"") for m in OPEN.finditer(block)}
        if b"vertices" not in found:
            if b"components" in found and nested is not None:
                nested.add(oid)
            continue
        vstart = found[b"vertices"][0]
        vend = _close(block, b"vertices", vstart)
        vtx = _elements(block, vstart, vend, b"vertex", VERTEX, VERTEX_ATTRS, np.float64)
        tstart = found.get(b"triangles", (-1, b""))[0]
        tend = _close(block, b"triangles", tstart)
        tri = _elements(block, tstart, tend, b"triangle", TRIANGLE, TRIANGLE_ATTRS, np.int64)
        yield oid, Mesh(vtx, tri)


def read_member_meshes(archive: zipfile.ZipFile, member: str, nested: set | None = None) -> dict[int, Mesh]:
    """All mesh objects in one model member, keyed by object id (object-local coordinates). ``nested``: a set that
    collects the ids of objects made of components rather than a mesh."""
    data = archive.read(member)
    try:
        check_unit(data, member)
        return dict(_block_meshes(data, nested))
    finally:
        del data
