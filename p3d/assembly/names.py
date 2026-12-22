"""What part names say. Half the projects name their parts for what they are (Head, L_Arm, SHOES, 右手护腕, rece);
the rest use digits, file names or sculpting tool names that say nothing. Where a name says something it is a
prior, never a rule: a part named for a hand most likely meets one named for an arm or a wrist, a left glove most
likely not a right arm. ``relation`` turns two names into +1 (they name neighbouring things, on the same side or no
side), -1 (they name opposite sides) or 0 (a name says nothing, or nothing about these two).

The vocabulary is generic (body parts, worn and held things, a base) in a few languages; a word it does not know
counts as saying nothing. Names are read as words (split at spaces, punctuation, digits and camel case) for
alphabetic scripts and by substring for CJK, whose names carry no spaces, the longest terms first."""

from __future__ import annotations

import re
from functools import lru_cache

# concept -> words naming it (lower case; CJK terms are matched inside a name, the others as whole words)
CONCEPTS = {
    "head": ("head", "heads", "kopf", "tete", "cabeza", "testa", "glowa", "głowa", "头", "頭", "头部"),
    "face": ("face", "mask", "visage", "cara", "twarz", "脸", "臉", "面具", "额头"),
    "eye": ("eye", "eyes", "eyeball", "eyeballs", "pupil", "auge", "augen", "ojo", "ojos", "oko", "oczy", "眼",
            "眼睛", "眼珠"),
    "ear": ("ear", "ears", "ohr", "oreja", "ucho", "uszy", "耳", "耳朵"),
    "hat": ("hat", "cap", "helmet", "crown", "hood", "helm", "sombrero", "casco", "czapka", "kapelusz",
            "帽", "帽子", "头盔"),
    "neck": ("neck", "hals", "cuello", "szyja", "脖", "脖子", "颈"),
    "torso": ("torso", "body", "chest", "shirt", "jacket", "coat", "robe", "korper", "körper", "cuerpo",
              "tulow", "tułów", "korpus", "上衣", "身体", "胸", "躯干"),
    "back": ("cape", "cloak", "wing", "wings", "backpack", "umhang", "capa", "peleryna", "披风", "斗篷", "翅膀"),
    "shoulder": ("shoulder", "shoulders", "pauldron", "schulter", "hombro", "肩", "肩膀"),
    "arm": ("arm", "arms", "forearm", "brazo", "braccio", "ramie", "ramię", "臂", "胳膊", "腕"),   # 腕: arm in Japanese
    "wrist": ("wrist", "bracer", "gauntlet", "cuff", "handgelenk", "muneca", "muñeca", "nadgarstek", "护腕", "手腕", "腕部",
              "手首"),
    "hand": ("hand", "hands", "fist", "glove", "gloves", "palm", "mano", "manos", "reka", "ręka", "rece", "ręce",
             "dlon", "dłoń", "手", "拳"),
    "held": ("weapon", "sword", "axe", "hammer", "shield", "staff", "spear", "gun", "blade", "knife", "bow", "wand",
             "club", "mace", "waffe", "schwert", "espada", "hacha", "miecz", "topor", "topór", "mlot", "młot",
             "武器", "剑", "刀", "斧", "锤", "盾", "枪", "杖", "手柄"),
    "waist": ("belt", "waist", "gurtel", "gürtel", "cinturon", "pas", "腰带", "腰"),
    "lower": ("skirt", "kilt", "pants", "trousers", "shorts", "hips", "falda", "spodnie", "spodnica",
              "spódnica", "裤子", "裤", "下摆", "裙"),
    "leg": ("leg", "legs", "thigh", "shin", "bein", "pierna", "noga", "nogi", "腿"),
    "foot": ("foot", "feet", "shoe", "shoes", "boot", "boots", "fuss", "fuß", "zapato", "stopa", "buty", "鞋", "脚", "靴"),
    "tail": ("tail", "schwanz", "ogon", "尾", "尾巴"),
    "base": ("base", "stand", "plinth", "pedestal", "platform", "sockel", "podstawa", "底座", "底盘"),
}

# concepts whose parts most likely meet (each pair both ways); pieces of one concept meet too (an eye in its eyeball)
NEIGHBOURS = {
    ("head", "face"), ("head", "eye"), ("face", "eye"), ("head", "ear"), ("head", "hat"), ("face", "hat"),
    ("head", "neck"), ("head", "torso"), ("neck", "torso"), ("torso", "back"), ("torso", "shoulder"),
    ("shoulder", "arm"), ("torso", "arm"), ("arm", "wrist"), ("arm", "hand"), ("wrist", "hand"), ("hand", "held"),
    ("torso", "waist"), ("waist", "lower"), ("torso", "lower"), ("lower", "leg"), ("torso", "leg"), ("leg", "foot"),
    ("lower", "foot"), ("foot", "base"), ("leg", "base"), ("torso", "tail"), ("lower", "tail"),
}

LEFT = ("left", "l", "links", "izquierda", "izq", "sinistra", "sinistro", "gauche", "lewy", "lewa", "lewe", "左")
RIGHT = ("right", "r", "rechts", "derecha", "destra", "destro", "droite", "prawy", "prawa", "prawe", "右")

_WORDS = {w: c for c, terms in CONCEPTS.items() for w in terms}
_GLUED = {"rear", "lear"}       # words that only look like a side letter glued to a known word (r + ear)
_FILE = re.compile(r"\.(stl|obj|3mf|step|stp|amf|ply)\b", re.I)
_CJK = re.compile(r"[぀-ヿ㐀-鿿豈-﫿]")


def _words(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)            # camel case: GearBody -> Gear Body
    text = re.sub(r"(?<![A-Za-z])([LR])(?=[A-Z][a-z])", r"\1 ", text)   # a side letter before a word: LHand
    return [w.lower() for w in re.split(r"[^\w]+|_|\d+", text) if w]


@lru_cache(maxsize=4096)
def read(name: str) -> tuple[frozenset, int]:
    """(concepts the name names, side: -1 left, +1 right, 0 none or both)."""
    text = _FILE.sub(" ", name or "")
    cjk = [(t, c) for c, terms in CONCEPTS.items() for t in terms if _CJK.search(t)]
    cjk += [(t, side) for side, terms in ((-1, LEFT), (1, RIGHT)) for t in terms if _CJK.search(t)]
    found, sides = set(), set()
    for term, what in sorted(cjk, key=lambda x: -len(x[0])):      # longest first: 眼珠 before 眼
        if term in text:
            (sides if isinstance(what, int) else found).add(what)
            text = text.replace(term, " ")
    for w in _words(text):
        if w not in _WORDS and w not in LEFT + RIGHT and w not in _GLUED and w[:1] in ("l", "r") and w[1:] in _WORDS:
            sides.add(-1 if w[0] == "l" else 1)        # a side letter glued to a known word: LHAND, rarm
            w = w[1:]
        found.update(c for c, terms in CONCEPTS.items() if w in terms)
        if w in LEFT:
            sides.add(-1)
        elif w in RIGHT:
            sides.add(1)
    return frozenset(found), (sides.pop() if len(sides) == 1 else 0)


def says(name: str) -> bool:
    """Whether the name names anything or a side."""
    concepts, side = read(name)
    return bool(concepts or side)


def part_name(object_name: str, volume_names: list) -> str:
    """The name to read for a part (an object of the project): the object's own name when it says something, else
    its volumes' name when they all say the same (one volume, or every colour of one part); a part whose volumes
    name different things (a head with its eyes) or nothing says nothing."""
    if says(object_name or ""):
        return object_name
    read_as = {read(n) for n in volume_names}
    return volume_names[0] if len(read_as) == 1 and says(volume_names[0]) else ""


def relation(a: str, b: str) -> int:
    """+1 when the two names name neighbouring things (or pieces of one) on the same side or without one, -1 when
    they name opposite sides, 0 when they say nothing about each other."""
    (ca, sa), (cb, sb) = read(a), read(b)
    if sa and sb and sa != sb:
        return -1
    if any(x == y or (x, y) in NEIGHBOURS or (y, x) in NEIGHBOURS for x in ca for y in cb):
        return 1
    return 0
