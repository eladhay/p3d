"""Local guidance and an allowlist of material reviewed for optional model requests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).with_name("data")
# Review changed references before updating their SHA-256 values. Never send a local
# replacement to the optional model simply because it uses a familiar filename.
DOCUMENTS = {
    "SKILL.bambu-safe-print.md": "f1b065c4ced44646be8cfb38da99dfa3c285f21e6708c9b587025b5e0406aa31",
    "SKILL.local-3d-printing.md": "4a0b1e1ff51beb7957b0e437db589fd60eb14389058efe05641bc023611eb067",
    "agent-privacy.md": "a43a5a22231da3da21a0554d3e8c4cb262851e0e0b729b61678ed0937c3b22f1",
    "automation-toolchain.md": "2e1cdc5058a7a9e02b7ab3ab7711cc867f7891b9cbfbaa571b4ebd4a54de5dc3",
    "bambu-3mf.md": "9d2c3dd1bce8b83950b90bdb32c2983eb91b7b1323a822eef2796a350ea6ef9e",
    "component-inventory.md": "3e5a4bbd2c32ba0117b3792ece084e6beb3d68caaaed7307a9e5a8f3addded86",
    "design-and-modification.md": "3d34034384975ffdbe85f62cb9c99623351661884afad4c8cd0de92084170832",
    "geometry-verification.md": "95ccc69de5155cc8c6ec50e33d1466665b23269c308000b8ac5c00d2d1169d75",
    "headless-bambu-evidence.md": "af8096b4392a2b8eb4ef7ecb57f106a27daf84bccd8837ce2f2d2df1d004f3f8",
    "preflight-record.md": "5cb1d336e0f6f6bd8cefbd092ba3deeaa72ed00768f37160dad4aeffd3414162",
}
RULES_SHA256 = "3c3970f5063ea4441d5863bb82ae5aa2da8f56c667067fdc693de1b23e7a9a84"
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
