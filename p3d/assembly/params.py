"""The assembly engine's tuned thresholds as data: ``GraphParams``.

Every number the engine was tuned on (distances, shares, weights, search widths, sample counts) is a field of one
group below, named after the module constant it replaced, in lower case (``graph.ROD_REACH`` is
``rods.rod_reach``). One frozen dataclass with a nested group per stage: one file to load and save, one hash for
the report, and each group is what one stage reads, so a disk cache hashes only the groups its computation reads.
Implementation limits that never change a result or only bound memory (byte caps, batch sizes, thread counts, I/O
limits, the preview writer's prime tower search caps) stay module constants and are not hashed.

The engine reads the params in force through a module-level handle per group (``ROD = group("rods")``, then
``ROD.rod_reach``): ``assemble_project(params=...)`` puts its params in force for the run (``using``); otherwise
the defaults are. The params in force are process-wide, so the engine's worker threads read the same values: one
set at a time per process.

Load and save: ``GraphParams.from_json(path)`` (missing keys take the defaults, unknown ones are an error),
``to_json()``. ``p3d assemble --params FILE`` or ``P3D_GRAPH_PARAMS=FILE`` runs with a file. Cache keys
(P3D_GRAPH_CACHE and the in-process feature cache) include ``digest`` of the groups the cached computation reads
(``graph.CACHE_GROUPS``): a changed threshold misses old entries; FEATURE_VERSION and SCORE_VERSION remain code
version salts, bumped only when an algorithm changes.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Optional

import numpy as np

ENV = "P3D_GRAPH_PARAMS"
PAIRS = {"features.grip_fit", "features.ring_radii", "tree.spare_refine", "saved.reg_coarse", "saved.reg_fine"}
# float values the engine divides by or strides a search by (``range``/``arange``): zero would raise or never
# advance (the support a joint needs divides its contact). A tuple's element is named with its index; a field
# named ``*step*`` or ``*band*`` (seating bands divide a residual) needs no entry. tests/test_graph_params.py walks
# the engine's source (aliases and derived properties included) and checks every float divisor or stride is covered.
POSITIVE = {"contact.contact_grid", "cuts.extent_mm", "cuts.flat_min_mm2", "cuts.outline_match",
            "cuts.outline_spin_deg", "evidence.large_support", "evidence.small_support", "evidence.support_mm2",
            "fit.fit_half_mm2", "fit.fit_voxel", "joints.coarse_slide", "photos.photo_fit_size", "rods.hang_azimuth_deg", "rods.hang_polar_deg",
            "rods.hang_roll_deg", "rods.rod_reach", "saved.reg_coarse[0]", "saved.reg_fine[0]"}
# integers the engine indexes a fixed table with: the largest valid value (photos.UPS has six up axes)
MAXIMUM = {"photos.photo_ups": 5}
# integer thresholds that may be 0: angles, colour distances and the name cap, each only compared or clamped. Every
# other positive integer default, a minimum count included (0 parts or pixels would let an empty case through to
# code that needs one), is a count, an iteration or a spin step and stays at least 1
MAY_BE_ZERO = {"cuts.outline_alt_gap_deg", "photos.photo_colour_reach", "photos.photo_same_colour", "rods.rod_face_deg",
               "tree.name_cap"}


def _domain(name: str, default, value):
    """``value`` within its default's domain: an index into a fixed table (MAXIMUM) within it, a count, iteration
    or spin step (a positive integer default not in MAY_BE_ZERO) at least 1, a divisor or stride (a field named
    ``*step*`` or ``*band*``, or in POSITIVE) above zero, and no tuned number negative (every default is at least
    zero)."""
    field = name.rsplit(".", 1)[-1]
    table = name.split("[", 1)[0]
    if table in MAXIMUM:
        if not 0 <= value <= MAXIMUM[table]:
            raise ValueError(f"param {name}: expected an index from 0 to {MAXIMUM[table]}, got {value!r}")
        return value
    if isinstance(default, int) and default >= 1 and table not in MAY_BE_ZERO and value < 1:
        raise ValueError(f"param {name}: expected an integer of at least 1, got {value!r}")
    if ("step" in field or "band" in field or name in POSITIVE) and default > 0 and value <= 0:
        raise ValueError(f"param {name}: expected a value above 0, got {value!r}")
    if default >= 0 and value < 0:
        raise ValueError(f"param {name}: expected a number of at least 0, got {value!r}")
    return value


def _coerce(name: str, default, value):
    """``value`` as the type of ``default``: an int stays an int (an integral float is taken), a float any finite
    number, a tuple a list or tuple of such numbers (a pair stays a pair)."""
    if isinstance(default, tuple):
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"param {name}: expected a non-empty list of numbers, got {value!r}")
        if name in PAIRS and len(value) != len(default):
            raise ValueError(f"param {name}: expected {len(default)} numbers, got {len(value)}")
        ints = all(isinstance(x, int) for x in default)
        # a pair's two numbers mean different things; any other list's elements share one domain, whatever their order
        refs = default if name in PAIRS else (min(default),) * len(value)
        return tuple(_coerce(f"{name}[{i}]", int(r) if ints else float(r), x)
                     for i, (r, x) in enumerate(zip(refs, value)))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"param {name}: expected a finite number, got {value!r}")
    if isinstance(default, int):
        if float(value) != int(value):
            raise ValueError(f"param {name}: expected an integer, got {value!r}")
        return _domain(name, default, int(value))
    return _domain(name, default, float(value))


class _Group:
    """A stage's params: each value is checked and normalised to its default's type when constructed, so equal
    params hash alike however they were written (``2`` and ``2.0`` for a float)."""

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _coerce(f"{_GROUP_NAME.get(type(self), '?')}.{f.name}", f.default,
                                                     getattr(self, f.name)))

_GROUP_NAME: dict = {}


@dataclass(frozen=True)
class FeaturesParams(_Group):
    """Joint features of a part (graph.py ``ports``, ``pegs``, ``rings``, ``shafts``, ``open_ports``): pockets,
    pegs, see-through rings and round shafts. Hashed into the feature, joint search and in-process feature caches."""

    coincident_mm: float = 0.01  # a sample is tested this far off its face: where it lies on another piece's face
    # closing radii at which pockets are looked for: pin holes to wrist sockets
    port_radii: tuple = (1.5, 2.0, 3.0, 4.5)
    port_max_depth: float = 12.0  # mm: a deeper pocket is read as a hole into a hollow (``_neck``)
    neck_radii: tuple = (9.0,)  # closing radii read only for holes into hollows (see ``_neck``) ...
    neck_max_radius: float = 8.0  # ... an opening at most this wide (radius) ...
    neck_behind: float = 2.5  # ... with the hollow behind it reaching this many opening radii from it
    # a pocket more than this full of other parts' material is taken (a pupil in its socket)
    open_max_fill: float = 0.3
    peg_radii: tuple = (1.5, 2.5, 4.0)  # mm: opening radii at which pegs are looked for
    tube_bore: float = 0.5  # a peg with no material this share of its outside radius from its axis is a tube ...
    # ... when at least this many outside radii long (a shorter one is a rim, not a post) ...
    tube_length: float = 1.0
    tube_min_length: float = 3.0  # mm: ... or at least this long (a short wide boss still plugs in by its outside)
    pin_elongation: float = 1.6  # a whole part counts as a pin only when this many times longer than it is wide ...
    pin_section: float = 2.0  # ... and its cross-section is no more than this many times wider one way than the other
    ring_directions: int = 240  # view directions a part is looked through for see-through holes
    ring_radii: tuple = (1.5, 8.0)  # mm: holes this wide (radius) are rings a shaft can pass through
    ring_wrap: float = 0.4  # share of a circle just outside the hole that is material where the ring is
    ring_depth: float = 8.0  # mm of a ring's channel whose wall a shaft lines
    ring_max: int = 6  # rings kept per part (the widest views of distinct holes)
    shaft_window: float = 6.0  # mm: a shaft segment's length along a long part ...
    shaft_step: float = 2.0  # ... read every this many mm
    # its surface within this share of its median radius from its axis (10th to 90th percentile)
    shaft_round: float = 0.25
    shaft_elongation: float = 3.0  # a part this many times longer than a segment's diameter has shafts
    # a shaft this many times a ring's radius fits it (a printed fist grips a little loose)
    grip_fit: tuple = (0.85, 1.25)
    # round windows in a row within this share of their stretch's median radius are one stretch
    shaft_taper: float = 0.15


@dataclass(frozen=True)
class EvidenceParams(_Group):
    """How a candidate pose is seated and scored, shared by the joint and resting-contact searches (graph.py
    ``seat_pose``, ``joint_score``, ``evidence``). Hashed into the joint search and resting-contact caches."""

    mate_keep_per_sites: int = 3  # candidates kept per pair of feature sites (a resting part's: per part)
    mate_max_pen: float = 0.05  # share of a candidate's surface that may lie deep inside the other part
    support_mm2: float = 120.0  # contact over which a joint's pocket fill is fully credible ...
    small_support: float = 0.6  # ... or this share of a smaller part's whole surface
    large_support: float = 0.12  # ... and at least this share of a large part's surface
    lined_mm: float = 0.4  # a pocket wall within this of the other part's surface is lined by it
    seat_bands: tuple = (2.0, 1.2, 0.8, 0.5)  # mm: surfaces this close are drawn together, band by band
    seat_steps: int = 10  # iterations per band
    seat_clearance: float = 0.05  # mm: the gap a seated surface settles at
    seat_max_turn_deg: float = 2.0  # per iteration: turned at most this ...
    seat_max_move: float = 0.5  # ... and moved at most this many mm
    collide_depth: float = 0.3  # mm: deeper than this inside a placed part is a collision ...

    @property
    def seat_max_turn(self) -> float:
        """``seat_max_turn_deg`` in radians."""
        return np.radians(self.seat_max_turn_deg)

    @property
    def audit_depth(self) -> float:
        """Deeper than this inside another placed part is a collision for the audit (three times
        ``collide_depth``); two pieces of one cut may overlap this much along their seam too."""
        return 3 * self.collide_depth


@dataclass(frozen=True)
class JointsParams(_Group):
    """The joint search between two parts' features (graph.py ``mate``): which feature pairings are tried,
    how widely, and when a joint is backed. Hashed into the joint search cache."""

    mate_slide_mm: float = 3.0  # facing pockets: their mouths meet within a few mm, slid this far each way ...
    mate_slide_step: float = 0.5  # ... in steps of this
    mate_keep: int = 24  # candidates a joint search keeps (best first)
    seed_max_pen: float = 0.3  # interpenetration a search setting may have and still seed a refinement
    max_pairings: int = 12  # feature pairings searched per pair of parts, closest in size first ...
    # ... plus this many of the rest that the saved layout puts closest, facing each other ...
    max_placed_pairings: int = 4
    max_large_pairings: int = 2  # ... plus this many of the rest whose smaller feature is largest
    scout_per_pair: int = 3  # spins of each feature pairing scouted by a light six-degree-of-freedom refinement ...
    scout_samples: int = 600  # ... on this many samples ...
    scout_bands: tuple = (2.0, 1.0, 0.5)  # ... with these seating bands ...
    scout_steps: int = 6  # ... of this many iterations each
    refine_per_pair: int = 3  # ... of which this many distinct poses are refined on the full sample
    refine_samples: int = 2000  # boundary samples of the child a refined pose is scored on
    peg_wall_mm: float = 0.75  # a part's surface this close to a peg's material voxels is the peg's surface
    plug_bite: float = 0.5  # mm a peg's corners may bite into its pocket's walls (press fit)
    pocket_points: int = 2000  # pocket points a joint's fill is read on ...
    pocket_points_coarse: int = 400  # ... and for its coarse search
    # a feature this close to a part's far end along its long axis, facing along it, is at its tip
    tip_mm: float = 4.0
    tip_facing_deg: float = 40.0  # ... its axis within this of the long axis (a blade at one end tilts a part's axis)
    tip_pairings: int = 4  # tip-to-tip pairings searched besides the size budget
    tip_align_deg: float = 45.0  # two parts joined tip to tip continue each other within this ...
    tip_lined: float = 0.8  # ... their key lined this well both ways ...
    tip_support_mm2: float = 15.0  # ... and bear on their end faces: this much contact there backs the joint fully
    key_clear: float = 0.5  # mm past a key's widest reach where its end face begins ...
    shoulder_mm: float = 2.0  # ... within this of the plane the key leaves its part from (a bevelled face)
    coarse_spin: int = 12  # degrees between spins of each feature pairing in the coarse search ...
    coarse_slide: float = 1.0  # ... mm between slides along the axis ...
    coarse_keep: int = 12  # ... and the best this many settings kept
    coarse_pair_min: float = 0.15  # a feature pairing whose best coarse score reaches this gets its own fine search
    sheathed: float = 0.5  # a peg with this share through a hole into a hollow is held as a pin in its hole ...
    neck_snug: float = 0.8  # ... when it is at least this share of the hole's radius (a thinner one rattles in it)
    seat_leash: float = 2.0  # mm past the features' size a seated feature is still at its partner ...
    seat_tilt_deg: float = 60.0  # ... turned no further than this from facing it
    grip_clear_mm: float = 0.5  # mm a ring's walls may bite into a shaft through it ...
    grip_bite: float = 0.02  # ... on at most this share of them
    grip_slide_mm: float = 3.0  # a ring may hold a stretch this far past the middle of its end windows
    grip_pairings: int = 12  # shaft-ring pairings searched per pair of parts, closest in size first

    @property
    def mate_slide(self) -> np.ndarray:
        """Slides tried along facing pockets' axes, mm."""
        return np.arange(-self.mate_slide_mm, self.mate_slide_mm + 0.01, self.mate_slide_step)

    @property
    def tip_align(self) -> float:
        """Cosine of ``tip_align_deg``."""
        return np.cos(np.radians(self.tip_align_deg))


@dataclass(frozen=True)
class ContactParams(_Group):
    """Resting contact: a part with no saved place laid against the root where it fits closest (graph.py
    ``contact_candidates``, ``in_seat``). Hashed into the resting-contact cache."""

    seated_step: float = 0.6  # mm stepped into the other part from a contact to look for this part's material ...
    seated_shared: float = 0.5  # ... found there over this share of the contact: the two share their volume, no seat
    seated_share: float = 0.3  # a part touching another over this share of its surface ...
    # ... where the contact's normals turn every way (the least eigenvalue of their moment) is seated
    seated_lock: float = 0.1
    seated_weight: float = 0.8  # a seat scores as a further face pair met does (MET_WEIGHT)
    contact_grid: float = 4.0  # mm: translations tried for a part resting against the root ...
    contact_seeds: int = 120  # ... of which the closest-fitting this many are seated
    contact_seed_pen: float = 0.4  # a seed may bite this deep a share (a snug part bites at an off-grid offset)
    contact_bands: tuple = (2.0, 1.2, 0.8, 0.5)  # mm: seating bands of a seed ...
    contact_steps: int = 8  # ... iterations per band
    contact_min_share: float = 0.2  # a part lying with this share of its surface on the root is held by contact
    contact_weight: float = 2.5  # its score per share of its surface in contact


@dataclass(frozen=True)
class FitParams(_Group):
    """The fit search (fit.py): where a part's surface fits closest against another's, turned as stored, by an FFT
    over every translation on coarse grids, then checked and refined on the parts' own surfaces. Hashed into the
    fit-search cache."""

    fit_voxel: float = 0.75  # mm: the coarse grids' voxel
    fit_overlap: float = 3.0  # surface or volume deep inside the other part counts this many times against
    fit_peaks: int = 48  # local peaks of the coarse score checked on the parts' surfaces ...
    fit_apart: float = 2.0  # ... at least this far apart (mm)
    fit_quick: int = 1500  # samples in that check
    fit_keep: int = 8  # places refined per pair ...
    fit_steps: tuple = (0.25, 0.125)  # ... by these steps (mm)
    fit_same_mm: float = 0.5  # places this close are one
    fit_samples: int = 6000  # boundary samples per part in the refined score
    fit_contact_mm: float = 0.3  # a sample this close to the other part's surface is in contact
    fit_deep_mm: float = 0.5  # a sample deeper than this inside the other part counts against
    fit_core_mm: float = 0.4  # volume deeper than this inside the other part is shared
    fit_workers: int = 2  # FFT threads
    fit_half_mm2: float = 200.0  # a place's score is half CONTACT_WEIGHT at this contact area (mm2)
    fit_max_cells: int = 48_000_000  # a pair's correlation grid at most this many cells: larger parts grid coarser
    fit_total_cells: int = 4_000_000_000  # all pairs' grids together at most this many: past it every pair coarser


@dataclass(frozen=True)
class RodsParams(_Group):
    """Rods spanning two parts end to end, chains that bend, and how a hanging part hangs (graph.py
    ``rod_candidates``, ``rod_end_site``, ``flexible``, ``hang``)."""

    rod_elongation: float = 3.0  # a rod is at least this many times longer than it is wide
    rod_reach: float = 1.5  # mm: a rod's end meets a piece within this (print clearance, cut kerf)
    rod_overlap: float = 0.5  # mm: how much shorter than the rod a gap may be (ends pressed into the pieces)
    rod_end_zone: float = 0.15  # share of its length at each end where a rod may meet a piece
    rod_spins: int = 12  # spins about its axis tried for a rod's section
    rod_score: float = 1.0  # each end meeting (two edges); a closer meeting adds up to half of this again
    flex_pieces: int = 4  # a rod of at least this many separate pieces (chain links) bends: it hangs
    fused_share: float = 0.01  # shells with more than this share of one's surface inside the other are one piece
    hang_polar_deg: int = 2  # directions tried for a hanging rod: polar ...
    hang_azimuth_deg: int = 5  # ... and azimuth steps
    hang_tie: float = 1.0  # mm: hanging poses this close in height are equally low ...
    floor_tol: float = 0.3  # mm: ... and may reach this far below the floor (the root's lowest point)
    rod_face_deg: int = 35  # a flat face of the end piece within this of square to the rod is one its end can meet
    rod_face_mm2: float = 1.0  # flat faces this small are never looked at for a rod's end
    hang_roll_deg: int = 30  # turns about the hanging direction tried (a lopsided weapon may fit only at some)


@dataclass(frozen=True)
class CutsParams(_Group):
    """Planar cuts: flat faces, their outlines and how two faces of one cut are matched and seated (graph.py
    ``flat_faces``, ``OutlineSearch``, ``cut_candidates``, ``fingerprint_cuts``, ``print_faces``,
    ``material_extent``)."""

    flat_min_mm2: float = 40.0  # flat faces this large are compared as possible cut faces ...
    cut_face_share: float = 0.05  # ... and, on a small part, faces this share of its surface (a fly cut in two) ...
    cut_face_min_mm2: float = 4.0  # ... down to this size
    flat_deg: float = 1.0  # neighbouring triangles this close in direction ...
    flat_mm: float = 0.05  # ... and this close to one plane are one flat face
    flat_merge_deg: float = 4.0  # neighbouring flat faces this close in direction are also offered as one
    # flat pieces this large, in one plane, broken apart by sliver or flipped triangles ...
    flat_shard_mm2: float = 1.0
    flat_exact_mm: float = 0.005  # ... are one face across triangles whose corners all lie this close to that plane
    flat_samples: int = 400  # samples per flat face for its coverage
    outline_step: float = 0.2  # mm between samples along a face's outline
    # two cut faces' areas within this share of the larger (a peg or socket changes them) ...
    outline_area: float = 0.12
    outline_length: float = 0.15  # ... and outline lengths within this share
    outline_spin_deg: int = 3  # spins tried when laying one outline on the other
    outline_alts: int = 3  # other spins kept when a face fits nearly as well at several (a square, a disc) ...
    outline_alt_share: float = 1.5  # ... their coarse fit within this many times the best's, plus OUTLINE_STEP ...
    outline_alt_gap_deg: int = 30  # ... and this far apart
    # mean outline distance, per mm of the face's size (square root of its area): a match
    outline_match: float = 0.015
    outline_exact: float = 0.003  # ... and one fitting as the two faces of one cut do (a wrist's cap on its cuff)
    cover_lift: float = 0.3  # mm off a face where another part's material is looked for ...
    cover_share: float = 0.5  # ... a face with less than this share of its samples near another part is bare
    # a pocket's mouth or a peg's base this close to a face's plane, facing out, is on it
    face_connector_mm: float = 1.0
    # an outline fit within ``cut_match`` (twice ``outline_match``) proposes pressing two flat faces together,
    # scored this much for a perfect fit, nothing at ``cut_match`` (contact adds the rest); two pieces of one cut
    # may overlap along their seam as deep as the audit allows any pair (``evidence.audit_depth``)
    cut_weight: float = 1.5
    # a cut pose turning a piece of an import to another piece of it as the saved view does,
    saved_turn_deg: float = 2.0
    saved_turn_weight: float = 0.5  # within this, is borne out by the source file and scores this much more
    # a part that meets its partner on several flat faces at once (feet on their footprints, a waist in its skirt's
    # opening) is held by all of them together, so each pair's outline may fit more loosely: within ``seat_match``
    # (four times ``cut_match``, mean outline distance per mm of the face's size) ...
    seat_area: float = 0.3  # ... its areas within this share of the larger ...
    seat_length: float = 0.35  # ... and outline lengths within this share, when another face pair meets too:
    met_plane_mm: float = 1.0  # faces opposed, the child's within this of the parent's plane ...
    met_centre: float = 0.25  # ... centres within this share of the parent face's size ...
    met_area: float = 0.5  # ... areas within this share of the larger
    # each such pair (two at most) adds this much: two faces meeting at once hold a part (as ``tree.solid`` does)
    met_weight: float = 0.8
    met_share: float = 0.5  # ... and this share of the smaller face's samples on the other face
    # a long outline matched this closely by one face pair alone is a fingerprint of the cut, not two boxes sharing a
    # face size: on the threshold benchmark every bare cut that fit within FINGERPRINT_MATCH on faces of FINGERPRINT_MM2
    # or more, with no rival pairing near, was right (11 pairs, 0 wrong); the wrong close fits were small faces or faces
    # several look-alike faces fit nearly as well (three similar inserts with scores from 0.0045 to 0.0065)
    fingerprint_match: float = 0.004  # mean outline distance per mm of the face's size ...
    fingerprint_mm2: float = 200.0  # ... both faces at least this large ...
    # ... and every other pairing taking either face, and the same pair at another spin (a rectangle fits two
    # ways), fitting this many times worse (and no closer than FINGERPRINT_MATCH); a dowel hole on either face
    # that the pose leaves unmatched rules it out too
    fingerprint_rival: float = 3.0
    seat_spins_keep: int = 3  # distinct valid spins of one face pair kept as candidates, best first ...
    seat_spin_same_deg: float = 2.0  # ... spins closer than this are one
    # a cut face that is its part's print face (on the bed in the project's plate layout) adds
    print_face_weight: float = 0.2
    # ... this much per side: designers lay a cut part on its cut face. Within this of the bed's
    print_face_deg: float = 5.0
    print_face_mm: float = 0.3  # ... normal and this close to the part's lowest point on the plate
    extent_steps: int = 8  # an edge with a vertex cut away is read at least this many steps along it ...
    # ... and at most this far apart (material between cutters narrower along it may be missed)
    extent_mm: float = 0.25
    extent_halvings: int = 9  # ... and each change of side halved this often (to 1/512 of a step)

    @property
    def cut_match(self) -> float:
        """An outline fit this close (twice ``outline_match``) proposes pressing two flat faces together."""
        return 2 * self.outline_match

    @property
    def seat_match(self) -> float:
        """A seat's looser outline fit (four times ``cut_match``)."""
        return 4 * self.cut_match


@dataclass(frozen=True)
class LayoutParams(_Group):
    """The saved frame: which members are trusted as the root, imports joined in it, and what the saved
    layout's heights and turns say about the assembly (graph.py ``validated_root``, ``layout_heights``,
    ``orientation_kept``, ``assemble_graph``)."""

    root_touch_mm: float = 1.0  # members within this of each other are joined (sample spacing included)
    sunk_share: float = 0.5  # a member with this share of its surface inside the others is not where it was saved
    inlay_sunk: float = 0.75  # ... unless a piece of an import in the root, then an inlay up to this share inside
    layout_height_min: int = 5  # parts the tree proves (or roots) needed to read a layout's height order ...
    # ... a share of the figure's height: the line their saved and assembled heights fit (most of them within it)
    # predicts a part's height, and a rest further off than it is no rest
    layout_height_tol: float = 0.1
    layout_levels: int = 3  # ... and separate saved levels among them (parts on two shelves fix no line) ...
    # ... a level starting over this share of the saved heights' span above the last one
    layout_level_gap: float = 0.05
    joined_shared: float = 0.05  # a share of one joined import's volume inside another beyond this: coincident solids
    layout_turn_deg: float = 5.0  # an attachment keeping its parts' relative turn in the saved view within this ...
    layout_turn_weight: float = 0.5  # ... adds this to its score (``layout_turn``)
    # when this share of the parts' best cut-face matches (at least LAYOUT_KEPT_MIN of them)
    layout_kept_share: float = 0.8
    layout_kept_min: int = 3  # keep that turn, the saved view kept every part's orientation ...
    layout_kept_deg: float = 20.0  # ... and attachments turning a part further than this from it are dropped
    sunk_move: float = 1.5  # a joint this strong moves a member its saved frame sank into others


@dataclass(frozen=True)
class TreeParams(_Group):
    """Choosing the tree (graph.py ``select_tree``, ``close_alternatives``, ``audit_collisions``, the verdict):
    beam widths, the weights of agreement, names and twins, collisions, resting places, trust and spare variants."""

    # more than this share of a part's surface deeper than ``evidence.collide_depth`` (the audit:
    # ``evidence.audit_depth``) inside a placed part is a collision
    collide_share: float = 0.02
    # ... and so is more than COLLIDE_SHARE of its volume inside one: its material deeper than AUDIT_DEPTH (read at
    # this many points tried in its box) inside the other's deeper than COLLIDE_DEPTH (two identical dowels placed
    # one on the other: their surfaces coincide, so no surface point is deep inside the other)
    inner_tries: int = 4000
    inner_keep: int = 600  # at most this many of those points are read; tried again up to INNER_ROUNDS times until
    inner_rounds: int = 4  # as many are found (a thin diagonal rod fills little of its box) ...
    inner_min: int = 50    # ... and a part with fewer than this many after them is not read so (one point would
    #                        make any local overlap a 100% share)
    seat_touch_mm: float = 1.0  # a part pressed into another no deeper than AUDIT_DEPTH, its overlap at most ...
    # ... this share of its surface within SEAT_TOUCH_MM of the other's, is seated against it
    seat_overlap: float = 0.25
    forest_beam: int = 12  # alternative partial assemblies kept at each step
    proof_beam: int = 4  # ... plus this many of those with the fewest attachments short of proof
    # ... plus this many that bear out the most solid evidence for their rank (on the root or within a unit not
    # yet attached)
    agree_beam: int = 4
    # ... plus this many with the strongest evidence, attached or not (a sub-assembly to hang later)
    sub_beam: int = 4
    attach_weight: float = 0.5  # while searching, a part hung on the root counts this much on top of its edge scores
    # each solid joint or proven cut a finished tree did not use but whose pose it reproduces
    agree_weight: float = 0.25
    agree_mm: float = 1.0  # ... within this far ...
    agree_deg: float = 5.0  # ... and this much turned
    # each edge whose parts' names name neighbouring things (hand and arm; -1 for a left part on a right one): a
    # prior that only breaks near ties (``names.relation``) ...
    name_weight: float = 0.1
    # ... counting at most this many edges either way over a whole tree: two trees' names differ by 0.4 at most,
    # under AMBIGUOUS_MARGIN, so names never overturn evidence outside a near tie
    name_cap: int = 2
    contact_same_mm: float = 1.0  # a resting place this close to a root joint's (and turned no more than ...
    contact_same_deg: float = 10.0  # ... this from it) is that joint
    contact_same_surface: float = 0.9  # ... as is one turned more whose surface lies this much where the joint's does
    # a part tied to nothing rests only where it fits this many times better than on any other part
    rest_distinct: float = 1.25
    rest_same_mm: float = 1.0  # two rests on one part closer than this are one seat
    # a tree scoring this close to the chosen one is as well supported by the evidence ...
    ambiguous_margin: float = 0.5
    ambiguous_mm: float = 2.0  # ... when some part's surface ends up this far from where the chosen tree put it
    # trees whose chains are hung to compare them (the best-scoring ones that rejoin a part)
    ambiguous_settles: int = 4
    twin_diff: float = 0.12  # shape descriptors this close (relative) mark two parts as twins (left / right)
    twin_bonus: float = 1.0  # an edge whose twin edge exists in the root
    solid: float = 0.8  # a joint this strong (before any structure bonus) anchors a part without a wider search
    # ... but holds a part in the verdict only this strong: on the threshold benchmark (accepted models, saved
    # hints removed, parts moved) 1 of 42 tree joints between 0.8 and 2.0 was right, and 6 of 7 from 2.39 up (the
    # 7th 1.0 mm off)
    trusted_joint: float = 2.0
    plug_fill: float = 0.1  # a peg must fill at least this share of the pocket it is in for its joint to be solid
    # a spare variant's surface lies within this share of its size of its twin's surface ...
    spare_near: float = 0.025
    spare_share: float = 0.8  # ... over at least this share of it, the two centred (as stored, or on principal axes)
    # principal variances closer than this share of the largest leave their axes arbitrary ...
    spare_isotropic: float = 0.1
    spare_turns: int = 120  # ... so this many turns spread over every rotation are read instead, and the best ...
    spare_refine: tuple = (3, 20)  # ... this many refined, each by this many rounds of closest-point fitting


@dataclass(frozen=True)
class PocketsParams(_Group):
    """Clear pockets (recess.py ``clear_recesses``), read by the placement stage and the graph's features
    alike. Hashed into the feature and joint search caches."""

    # share of the straight insertion path (mouth swept outwards) allowed to hit material
    max_path_blocked: float = 0.05
    # a pocket containing more than a trace of another piece (even a thin shell) is not clear
    max_occupied: float = 0.005


@dataclass(frozen=True)
class PlacementParams(_Group):
    """The placement stage: rigid groups placed by search (rigid.py), grouped validation (grouped.py),
    authoring-frame recovery (solver.py), clipped contact search (contact.py) and cut-connector pairs
    (cut_connectors.py)."""

    # -- contact.py
    clip_steps: int = 24  # a clipped face is searched on a grid of reach / CLIP_STEPS around the point
    no_cap_reach: float = 2.0  # mm past a removed nearest point that an uncapped clipped search looks
    # -- cut_connectors.py
    aligned_mm: float = 0.25  # mouths this close and axes within ALIGNED_DEG: the pair already agrees
    aligned_deg: float = 1.5  # degrees
    accept_mm: float = 0.5  # a fit leaving pairs further apart than this cannot be the assembled pose
    accept_deg: float = 3.0  # degrees
    # -- grouped.py
    # groups overlapping deeper than this (coarse screen only; the fine check uses the print tolerances) ...
    max_intergroup_depth_mm: float = 1.0
    max_intergroup_fraction: float = 0.01  # ... with more than this share of a group's samples that deep
    # imports the designer placed together that overlap beyond a line width on less than this share of the sampled
    # surface (and no deeper than designed interference) touch at a spot
    joined_spot: float = 0.001
    # a share of one joined import's volume inside another beyond this, with their surfaces only meeting, is
    # coincidence to check
    joined_shared: float = 0.05
    # -- rigid.py
    ambiguity_margin: float = 0.02  # objective units (contact fraction scale)
    recess_trials: int = 8  # clear recesses tried per loose part (largest first)
    min_recess_fill: float = 0.3  # a recess seat must fill at least this share of the recesses it touches
    basins: int = 300  # distinct coarse basins that may get a cheap local check before refinement
    tier1_batch: int = 30  # checked in coarse-rank order, this many at a time (see _search)
    tier2: int = 30  # of those, how many get a finer local search
    tie: float = 0.01  # objective difference treated as a tie, broken by evidence (saved frame, symmetry)
    saved_contact_ratio: float = 0.5  # a valid saved position is kept when it seats the group at least half as well
    min_seat_contact: float = 0.02  # contact fraction a seat needs at least
    symmetry_min_span: float = 0.3  # symmetry prior only when the moving group spans >= 30 % of the placed extent
    piece_samples: int = 20000  # surface samples per piece when telling which placed pieces touch
    # -- solver.py
    contact_tol: float = 0.4  # mm: surfaces this close touch (authoring-frame recovery)
    deep_tol: float = 0.3  # mm: deeper than this inside another part penetrates it


@dataclass(frozen=True)
class BridgesParams(_Group):
    """Bridging parts in placement (rigid.py ``place_bridging``): which placed pieces a part joins and how
    far its ends may be from them."""

    bridge_touch: float = 1.0  # mm: placed pieces this close are one piece (sample spacing included)
    bridge_reach: float = 1.5  # mm: a bridging part meets a piece within this (print clearance, cut kerf)
    bridge_candidates: int = 20000  # translation grid size per pair of pieces a part could join
    bridge_seeds: int = 6  # best grid translations seated per pair of pieces
    bridge_screen_candidates: int = 2500  # a rod's turns are first screened on this coarser grid per pair
    bridge_screen_seeds: int = 2  # and this many seeds per pair
    bridge_screen_keep: int = 4  # the turns that bridge best in the screen are searched again in full
    bridge_patch: float = 0.5  # mm: surface within this of a meeting's gap belongs to that meeting
    bridge_elongation: float = 3.0  # a bridge is at least this many times longer than it is wide
    bridge_end_zone: float = 0.15  # share of its length at each end where a bridge may meet a piece
    shield_depth: float = 0.3  # mm: another object's cutter overlapping a piece deeper than this reaches into it


@dataclass(frozen=True)
class SavedParams(_Group):
    """Decoding the saved assembly view (saved.py): arrangement origins, source-offset scenes, frames that
    share imports, registering joined imports and parked members; and kit plates (plates.py)."""

    key_tol: float = 0.05  # mm: origins closer than this are one arrangement origin
    contact_tol: float = 0.5  # mm: members this close touch
    src_min: int = 3  # a source-offset scene is a rigid unit only with at least this many parts ...
    # ... holding this share of the objects with a source offset (one scene, not a print batch)
    src_cover: float = 0.6
    src_inlay: float = 0.02  # a part this small against another (surface area) may sit deep in it: an eye in a cowl
    # a source scene's parts may run into each other no deeper than this share of a part's surface (a scene
    # read from separately centred kit plates runs through itself)
    src_overlap: float = 0.2
    src_same: float = 1e-3  # the volumes of one object agree on its pose to this (largest entry difference)
    same_turn: float = 1e-3  # assembly-view rotations this close (largest entry difference) are one orientation
    shared_knit: int = 2  # a frame joins another when, placed together, they form at least this many fewer pieces ...
    # ... and no member has more than this share of its surface deep inside the other's parts
    shared_overlap: float = 0.4
    # an import whose bounding box is centred on its origin to this share of its extent ...
    shared_centred: float = 0.05
    # ... shares another centred frame only where its extent is at least this share of the other's
    shared_span: float = 0.5
    shared_interior: int = 20000  # points drawn in a member's box for its interior samples (up to 3000 of them kept)
    # an object with no offset whose volume lies this much inside the frame's parts is not seated (an open one:
    # whose surface lies this much on theirs)
    loose_within: float = 0.5
    reg_range: float = 40.0  # mm: a joined import is searched this far each way for the place it seats snugly ...
    reg_coarse: tuple = (4.0, 2.2)  # ... first on a grid of this step, its surface counted snug within this band ...
    reg_fine: tuple = (1.0, 0.4)  # ... then around the best of those at this step and band
    # an import touching the rest snugly over this share of the smaller one's surface, and deep inside nowhere, is
    # in place: no search
    reg_seated: float = 0.1
    reg_near: float = 1.0  # mm: snug band of that test, measured on each member's own (coarser) field
    # a shift is taken only where at most this share of the import's surface is deep inside ...
    reg_inside: float = 0.005
    reg_gain: float = 2.0  # ... and it seats at least this many times more snugly than where its offset put it ...
    # ... and 2 mm away along every axis, both ways, it seats less snugly than this share of that: pinned in every
    # direction, not one place on a surface it could slide along
    reg_sharp: float = 0.9
    reg_deep: float = 10.0  # the search scores the snug share less this many times the share deep inside
    reg_free_range: float = 60.0  # mm: an import that did not join by its offsets is searched this far each way ...
    # ... and joins only where at least this share of its surface seats snugly (or this ...
    reg_free_snug: float = 0.25
    reg_free_area: float = 2000.0  # ... much, mm², of a large import touching the rest only in places) ...
    # ... and any other place (of its REG_FREE_PEAKS strongest) scores at most this share of it
    reg_free_distinct: float = 0.8
    reg_free_peaks: int = 10  # strongest places of the free search compared
    # grid steps: the neighbours (faces, edges, corners) a peak of the free search must top
    reg_free_neighbour: float = 1.75
    # surface samples of the import measured at each shift (the coarse grid uses the first ...
    reg_samples: int = 6000
    reg_coarse_samples: int = 1500  # ... this many of them ...
    reg_free_coarse_samples: int = 500  # ... a free import's this many)
    reg_prune: float = 3.0  # voxels of read error allowed when a shift is scored from its sample centre alone
    # zero-offset members whose centres all lie this close share a plate spot, not a frame ...
    parked_spot_mm: float = 1.0
    # ... when they are not one connected whole or this share of a surface is deep in another
    parked_overlap: float = 0.05
    parked_depth: float = 0.5  # mm: deeper than this inside another member is overlap (coincident faces are not)
    buried: float = 0.9  # share of a member's surface inside another member that marks it as parked, not placed
    # -- plates.py
    plate_gap_mm: float = 0.5  # pieces of one mesh whose boxes come this close are one part of a kit plate ...
    plate_bed_mm: float = 0.2  # ... and each part rests on the bed: its lowest point this close to the object's


@dataclass(frozen=True)
class WholeParams(_Group):
    """Whole-model checks of a result (whole.py, pipeline.py ``_judge_whole``): standing upright, level,
    bare cut faces."""

    # -- pipeline.py
    level_deg: float = 1.0  # a result standing only this far tipped stands level; further, an axis turn may level it
    # -- whole.py
    stand_tilt_deg: float = 45.0  # a resting face this close to straight down counts as standing upright
    bare_min_mm2: float = 40.0  # flat faces at least this large count (cut faces, seats; not facets of a sculpt)
    bare_reach_mm: float = 1.0  # a face point with another part this close is covered
    bare_share: float = 0.7  # more than this share of the flat-face area bare is a judgment (accepted models <= 0.52)
    bare_samples: int = 30000  # surface samples per part for the covering test
    bare_min_faces: int = 20  # fewer flat faces than this say nothing (a model of plain blocks is all flat faces)
    cut_samples: int = 3000  # random points per negative volume estimating how much of a solid it removes
    # points per mm2 on the faces negative volumes cut (about 1 mm apart, the covering reach)
    cut_face_density: float = 1.0
    rest_same: float = 0.98  # a flat face this parallel to the resting face (normal dot product) ...
    rest_near_mm: float = 2.0  # ... with its centre this close to its plane is what the model stands on


@dataclass(frozen=True)
class PhotosParams(_Group):
    """Judging arrangements against the project's photos (photos.py, pipeline.py ``_photo_judge``)."""

    # -- photos.py
    photo_size: int = 320  # px: photos are read at most this large on their longer side (colours are told there)
    photo_fit_size: int = 128  # px: ... and compared with renders at most this large (the samples cover it solidly)
    # weight of the silhouette's overlap in a photo's score (the rest: the colours' mean)
    photo_silhouette: float = 0.3
    photo_min_score: float = 0.35  # a photo whose fitted score stays below this is not a usable view of the model
    photo_min_pixels: int = 50  # a colour with fewer pixels than this in the photo is not scored
    photo_colour_reach: int = 60  # a pixel further than this from every filament colour (weighted L*a*b*) takes none
    photo_lightness: float = 0.4  # weight of lightness in that distance
    photo_same_colour: int = 12  # filament colours closer than this (weighted L*a*b*) are one colour to the photos
    photo_max_cover: float = 0.6  # a "model" covering more of the photo than this is a background not told apart
    photo_stretch: float = 3.0  # a photo's chroma is stretched at most this much towards the palette's
    photo_samples: int = 12000  # surface samples of the whole model drawn per view
    photo_turn_step: int = 15  # degrees between the coarse sweep's camera turns
    photo_tilts: tuple = (0, 15, 30)  # degrees of the coarse sweep's camera tilts (looking down at the model)
    photo_refine: int = 4  # the best this many coarse cameras are refined
    # the model's up axes tried (indices into UPS): +Z, or +Y as some modelling tools store it (any axis would let
    # a wrong arrangement turned on its side pass for the photo's)
    photo_ups: tuple = (0, 2)
    photo_alt_refine: int = 120  # Nelder-Mead steps refining the chosen result's camera for an alternative
    # -- pipeline.py
    photo_favour_min: int = 2  # usable photos needed before the photos are said to favour one arrangement

@dataclass(frozen=True)
class GraphParams:
    """All tuned thresholds of the engine, a group per stage (see the module docstring)."""

    features: FeaturesParams = field(default_factory=FeaturesParams)
    evidence: EvidenceParams = field(default_factory=EvidenceParams)
    joints: JointsParams = field(default_factory=JointsParams)
    contact: ContactParams = field(default_factory=ContactParams)
    fit: FitParams = field(default_factory=FitParams)
    rods: RodsParams = field(default_factory=RodsParams)
    cuts: CutsParams = field(default_factory=CutsParams)
    layout: LayoutParams = field(default_factory=LayoutParams)
    tree: TreeParams = field(default_factory=TreeParams)
    pockets: PocketsParams = field(default_factory=PocketsParams)
    placement: PlacementParams = field(default_factory=PlacementParams)
    bridges: BridgesParams = field(default_factory=BridgesParams)
    saved: SavedParams = field(default_factory=SavedParams)
    whole: WholeParams = field(default_factory=WholeParams)
    photos: PhotosParams = field(default_factory=PhotosParams)

    def __post_init__(self):
        for f in fields(self):
            if type(getattr(self, f.name)) is not _GROUP_TYPE[f.name]:
                raise TypeError(f"GraphParams.{f.name} must be a {_GROUP_TYPE[f.name].__name__}")

    def to_dict(self) -> dict:
        """``{group: {param: value}}``, every param (tuples as lists)."""
        return json.loads(json.dumps(asdict(self)))

    def to_json(self, path: Optional[str | os.PathLike] = None) -> str:
        """The params as JSON (every param, grouped); also written to ``path`` when given."""
        text = json.dumps(self.to_dict(), indent=2) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_dict(cls, data: dict) -> "GraphParams":
        """Params from ``{group: {param: value}}``: missing groups and params take the defaults; an unknown group
        or param, or a value of the wrong kind, is an error (a misspelt threshold would otherwise be ignored)."""
        if not isinstance(data, dict):
            raise ValueError("params: expected a JSON object of groups")
        unknown = sorted(set(data) - set(GROUPS))
        if unknown:
            raise ValueError(f"unknown params group(s) {unknown}; groups are {list(GROUPS)}")
        groups = {}
        for g, values in data.items():
            if not isinstance(values, dict):
                raise ValueError(f"params group {g}: expected an object of params")
            known = {f.name for f in fields(_GROUP_TYPE[g])}
            bad = sorted(set(values) - known)
            if bad:
                raise ValueError(f"unknown param(s) {[f'{g}.{k}' for k in bad]}")
            groups[g] = _GROUP_TYPE[g](**values)
        return cls(**groups)

    @classmethod
    def from_json(cls, path: str | os.PathLike) -> "GraphParams":
        """Params from a JSON file (see ``from_dict``)."""
        try:
            data = json.loads(Path(path).read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"params file {path}: {exc}") from None
        return cls.from_dict(data)

    @classmethod
    def resolve(cls, params=None) -> "GraphParams":
        """``params`` itself, or loaded from that path; when None, from the file ``P3D_GRAPH_PARAMS`` names, else
        the defaults."""
        if isinstance(params, GraphParams):
            return params
        if params is None:
            params = os.environ.get(ENV) or None
        return DEFAULT if params is None else cls.from_json(params)

    def digest(self, *groups: str) -> str:
        """A stable hash of the named groups' values (all groups when none are named): what a cache key holds so a
        changed threshold misses entries computed with another."""
        return _digest(self, groups or GROUPS)

    def changed(self) -> dict:
        """``{group: {param: value}}`` of the params that differ from the defaults."""
        mine, base = self.to_dict(), DEFAULT.to_dict()
        out = {g: {k: v for k, v in mine[g].items() if v != base[g][k]} for g in GROUPS}
        return {g: v for g, v in out.items() if v}

    def record(self) -> dict:
        """What a report records: the params' hash, and every param and the changed ones when not the defaults."""
        out = {"hash": self.digest(), "default": self == DEFAULT}
        if not out["default"]:
            out["changed"] = self.changed()
            out["values"] = self.to_dict()
        return out

    def with_changes(self, **groups: dict) -> "GraphParams":
        """A copy with some params changed: ``p.with_changes(rods={"rod_reach": 2.0})``."""
        bad = sorted(set(groups) - set(GROUPS))
        if bad:
            raise ValueError(f"unknown params group(s) {bad}")
        return replace(self, **{g: replace(getattr(self, g), **v) for g, v in groups.items()})


GROUPS = tuple(f.name for f in fields(GraphParams))
_GROUP_TYPE = {f.name: f.default_factory for f in fields(GraphParams)}
_GROUP_NAME.update({t: g for g, t in _GROUP_TYPE.items()})


@functools.lru_cache(maxsize=256)
def _digest(params: GraphParams, groups: tuple) -> str:
    data = params.to_dict()
    unknown = sorted(set(groups) - set(GROUPS))
    if unknown:
        raise ValueError(f"unknown params group(s) {unknown}")
    text = json.dumps({g: data[g] for g in sorted(set(groups))}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


DEFAULT = GraphParams()
_ACTIVE = DEFAULT


def active() -> GraphParams:
    """The params in force."""
    return _ACTIVE


@contextmanager
def using(params: Optional[GraphParams]):
    """Put ``params`` in force (process-wide) for the block; None keeps those in force."""
    global _ACTIVE
    if params is None:
        yield _ACTIVE
        return
    if not isinstance(params, GraphParams):
        raise TypeError("using() takes a GraphParams")
    before, _ACTIVE = _ACTIVE, params
    try:
        yield params
    finally:
        _ACTIVE = before


class group:
    """A module's handle on one group of the params in force: ``ROD = group("rods")``, then ``ROD.rod_reach`` reads
    the value of the params in force at that moment."""

    __slots__ = ("_name",)

    def __init__(self, name: str):
        if name not in GROUPS:
            raise ValueError(f"unknown params group {name!r}")
        object.__setattr__(self, "_name", name)

    def __getattr__(self, key: str):
        return getattr(getattr(_ACTIVE, self._name), key)

    def __setattr__(self, key, value):
        raise AttributeError("params are read-only: put other GraphParams in force with using()")

    def __repr__(self) -> str:
        return f"group({self._name!r})"
