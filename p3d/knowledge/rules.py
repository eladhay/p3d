"""Local guidance and an allowlist of material reviewed for optional model requests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).with_name("data")
# Review changed references before updating their SHA-256 values. Never send a local
# replacement to the optional model simply because it uses a familiar filename.
DOCUMENTS = {
    "SKILL.bambu-safe-print.md": "f113ddc867fe6da4e3e3707b38319bf1c8cef9032af54b19bd236984f5a44941",
    "SKILL.local-3d-printing.md": "5d5ff84c5d9a04bf114ee98e48799b3b69e8448784c0aa3ebad2b2e3844ae079",
    "agent-privacy.md": "a43a5a22231da3da21a0554d3e8c4cb262851e0e0b729b61678ed0937c3b22f1",
    "automation-toolchain.md": "904a68daa81286002f0bc2bcfec4edb00243c6103f8a60cd303f6ff7db4e8834",
    "bambu-3mf.md": "5e1d501a3a04bf0b13ac795b0fd8af29a36126e3502a70bd68356c76a8c4167f",
    "component-inventory.md": "e1f910498f33ddb6700e632625afee47985e2ebd87139e381626584d2f1e40ff",
    "design-and-modification.md": "9dd2416b1febb69fc67a6b14e9fd5b9768b2d08f4e1ef572dda94cefa8069475",
    "geometry-verification.md": "f0adc9f55b5e7f6ce69504c1da12500b30c9cae50c1af16082e90ed89184306b",
    "headless-bambu-evidence.md": "feed9ca60fbfe6a5bada17c8a91d8318cb56e73d356dfbc87e15d74ea6837a90",
    "preflight-record.md": "05c345f154e75a0426ea349ceb43fe83172948d6253908a77c71a471767b3b14",
}
RULES_SHA256 = "3be21b732d8e636d97c8305d4d94030bd920124e12d512a37ad5606c5f91d6eb"
TOPICS = ("assembly", "multicolor", "slicing", "fit", "inventory", "mesh", "decoration", "functional", "process", "general")


def _read(name: str, expected: str | None) -> str:
    path = DATA / name
    if DATA.is_symlink() or path.is_symlink() or not path.is_file():
        raise FileNotFoundError("missing reference document")
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise PermissionError("reference content is not approved for model requests")
    return data.decode("utf-8")


def load(*, for_agent: bool = False) -> dict:
    return json.loads(_read("rules.json", RULES_SHA256 if for_agent else None))


def rules_for(topics: list[str] | None = None, *, for_agent: bool = False) -> list[dict]:
    rules = load(for_agent=for_agent)["learned_defaults"]
    if not topics:
        return rules
    wanted = set(topics)
    return [r for r in rules if wanted & set(r["tags"])]


def ladder() -> list[dict]:
    return load()["verification_ladder"]


def list_docs() -> list[str]:
    return list(DOCUMENTS)


def read_doc(name: str, *, for_agent: bool = False) -> str:
    if not isinstance(name, str) or name not in DOCUMENTS:
        raise FileNotFoundError("unknown reference document")
    return _read(name, DOCUMENTS[name] if for_agent else None)
