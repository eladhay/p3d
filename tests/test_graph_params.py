"""GraphParams: the engine's tuned thresholds as data (defaults, JSON, cache keys, reaching the code)."""
import ast
import collections
import json
import os
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np

from p3d.assembly import graph, params, photos, pipeline, rigid, saved
from p3d.assembly.params import DEFAULT, ENV, GROUPS, GraphParams, active, using
from tests.helpers import box, write_bambu_like_3mf

# Original module defaults, retained as parameter and value pairs
OLD = {
    "graph.COINCIDENT_MM": ("features.coincident_mm", 0.01),
    "graph.PORT_RADII": ("features.port_radii", [1.5, 2.0, 3.0, 4.5]),
    "graph.PORT_MAX_DEPTH": ("features.port_max_depth", 12.0),
    "graph.NECK_RADII": ("features.neck_radii", [9.0]),
    "graph.NECK_MAX_RADIUS": ("features.neck_max_radius", 8.0),
    "graph.NECK_BEHIND": ("features.neck_behind", 2.5),
    "graph.OPEN_MAX_FILL": ("features.open_max_fill", 0.3),
    "graph.PEG_RADII": ("features.peg_radii", [1.5, 2.5, 4.0]),
    "graph.TUBE_BORE": ("features.tube_bore", 0.5),
    "graph.TUBE_LENGTH": ("features.tube_length", 1.0),
    "graph.TUBE_MIN_LENGTH": ("features.tube_min_length", 3.0),
    "graph.PIN_ELONGATION": ("features.pin_elongation", 1.6),
    "graph.PIN_SECTION": ("features.pin_section", 2.0),
    "graph.RING_DIRECTIONS": ("features.ring_directions", 240),
    "graph.RING_RADII": ("features.ring_radii", [1.5, 8.0]),
    "graph.RING_WRAP": ("features.ring_wrap", 0.4),
    "graph.RING_DEPTH": ("features.ring_depth", 8.0),
    "graph.RING_MAX": ("features.ring_max", 6),
    "graph.SHAFT_WINDOW": ("features.shaft_window", 6.0),
    "graph.SHAFT_STEP": ("features.shaft_step", 2.0),
    "graph.SHAFT_ROUND": ("features.shaft_round", 0.25),
    "graph.SHAFT_ELONGATION": ("features.shaft_elongation", 3.0),
    "graph.SHAFT_TAPER": ("features.shaft_taper", 0.15),
    "graph.GRIP_FIT": ("features.grip_fit", [0.85, 1.25]),
    "graph.COLLIDE_DEPTH": ("evidence.collide_depth", 0.3),
    "graph.LINED_MM": ("evidence.lined_mm", 0.4),
    "graph.SUPPORT_MM2": ("evidence.support_mm2", 120.0),
    "graph.SMALL_SUPPORT": ("evidence.small_support", 0.6),
    "graph.LARGE_SUPPORT": ("evidence.large_support", 0.12),
    "graph.SEAT_CLEARANCE": ("evidence.seat_clearance", 0.05),
    "graph.SEAT_MAX_MOVE": ("evidence.seat_max_move", 0.5),
    "graph.MATE_MAX_PEN": ("evidence.mate_max_pen", 0.05),
    "graph.MATE_KEEP_PER_SITES": ("evidence.mate_keep_per_sites", 3),
    "graph.AUDIT_DEPTH": ("evidence.audit_depth", 0.8999999999999999),
    "graph.MATE_SLIDE": ("joints.mate_slide", [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
    "graph.MATE_KEEP": ("joints.mate_keep", 24),
    "graph.SEED_MAX_PEN": ("joints.seed_max_pen", 0.3),
    "graph.MAX_PAIRINGS": ("joints.max_pairings", 12),
    "graph.MAX_PLACED_PAIRINGS": ("joints.max_placed_pairings", 4),
    "graph.MAX_LARGE_PAIRINGS": ("joints.max_large_pairings", 2),
    "graph.SCOUT_PER_PAIR": ("joints.scout_per_pair", 3),
    "graph.SCOUT_SAMPLES": ("joints.scout_samples", 600),
    "graph.SCOUT_BANDS": ("joints.scout_bands", [2.0, 1.0, 0.5]),
    "graph.SCOUT_STEPS": ("joints.scout_steps", 6),
    "graph.REFINE_PER_PAIR": ("joints.refine_per_pair", 3),
    "graph.REFINE_SAMPLES": ("joints.refine_samples", 2000),
    "graph.PEG_WALL_MM": ("joints.peg_wall_mm", 0.75),
    "graph.PLUG_BITE": ("joints.plug_bite", 0.5),
    "graph.POCKET_POINTS": ("joints.pocket_points", 2000),
    "graph.POCKET_POINTS_COARSE": ("joints.pocket_points_coarse", 400),
    "graph.TIP_MM": ("joints.tip_mm", 4.0),
    "graph.TIP_FACING_DEG": ("joints.tip_facing_deg", 40.0),
    "graph.TIP_PAIRINGS": ("joints.tip_pairings", 4),
    "graph.TIP_ALIGN": ("joints.tip_align", 0.7071067811865476),
    "graph.TIP_LINED": ("joints.tip_lined", 0.8),
    "graph.TIP_SUPPORT_MM2": ("joints.tip_support_mm2", 15.0),
    "graph.KEY_CLEAR": ("joints.key_clear", 0.5),
    "graph.SHOULDER_MM": ("joints.shoulder_mm", 2.0),
    "graph.COARSE_SPIN": ("joints.coarse_spin", 12),
    "graph.COARSE_SLIDE": ("joints.coarse_slide", 1.0),
    "graph.COARSE_KEEP": ("joints.coarse_keep", 12),
    "graph.COARSE_PAIR_MIN": ("joints.coarse_pair_min", 0.15),
    "graph.SHEATHED": ("joints.sheathed", 0.5),
    "graph.NECK_SNUG": ("joints.neck_snug", 0.8),
    "graph.SEAT_BANDS": ("evidence.seat_bands", [2.0, 1.2, 0.8, 0.5]),
    "graph.SEAT_STEPS": ("evidence.seat_steps", 10),
    "graph.SEAT_MAX_TURN": ("evidence.seat_max_turn", 0.03490658503988659),
    "graph.SEAT_LEASH": ("joints.seat_leash", 2.0),
    "graph.SEAT_TILT_DEG": ("joints.seat_tilt_deg", 60.0),
    "graph.GRIP_CLEAR_MM": ("joints.grip_clear_mm", 0.5),
    "graph.GRIP_BITE": ("joints.grip_bite", 0.02),
    "graph.GRIP_SLIDE_MM": ("joints.grip_slide_mm", 3.0),
    "graph.GRIP_PAIRINGS": ("joints.grip_pairings", 12),
    "graph.SEATED_STEP": ("contact.seated_step", 0.6),
    "graph.SEATED_SHARED": ("contact.seated_shared", 0.5),
    "graph.SEATED_SHARE": ("contact.seated_share", 0.3),
    "graph.SEATED_LOCK": ("contact.seated_lock", 0.1),
    "graph.SEATED_WEIGHT": ("contact.seated_weight", 0.8),
    "graph.CONTACT_GRID": ("contact.contact_grid", 4.0),
    "graph.CONTACT_SEEDS": ("contact.contact_seeds", 120),
    "graph.CONTACT_SEED_PEN": ("contact.contact_seed_pen", 0.4),
    "graph.CONTACT_BANDS": ("contact.contact_bands", [2.0, 1.2, 0.8, 0.5]),
    "graph.CONTACT_STEPS": ("contact.contact_steps", 8),
    "graph.CONTACT_MIN_SHARE": ("contact.contact_min_share", 0.2),
    "graph.CONTACT_WEIGHT": ("contact.contact_weight", 2.5),
    "graph.ROD_ELONGATION": ("rods.rod_elongation", 3.0),
    "graph.ROD_REACH": ("rods.rod_reach", 1.5),
    "graph.ROD_OVERLAP": ("rods.rod_overlap", 0.5),
    "graph.ROD_END_ZONE": ("rods.rod_end_zone", 0.15),
    "graph.ROD_SPINS": ("rods.rod_spins", 12),
    "graph.ROD_SCORE": ("rods.rod_score", 1.0),
    "graph.FLEX_PIECES": ("rods.flex_pieces", 4),
    "graph.FUSED_SHARE": ("rods.fused_share", 0.01),
    "graph.ROD_FACE_DEG": ("rods.rod_face_deg", 35),
    "graph.ROD_FACE_MM2": ("rods.rod_face_mm2", 1.0),
    "graph.HANG_POLAR_DEG": ("rods.hang_polar_deg", 2),
    "graph.HANG_AZIMUTH_DEG": ("rods.hang_azimuth_deg", 5),
    "graph.HANG_TIE": ("rods.hang_tie", 1.0),
    "graph.FLOOR_TOL": ("rods.floor_tol", 0.3),
    "graph.HANG_ROLL_DEG": ("rods.hang_roll_deg", 30),
    "graph.FLAT_MIN_MM2": ("cuts.flat_min_mm2", 40.0),
    "graph.CUT_FACE_SHARE": ("cuts.cut_face_share", 0.05),
    "graph.CUT_FACE_MIN_MM2": ("cuts.cut_face_min_mm2", 4.0),
    "graph.FLAT_DEG": ("cuts.flat_deg", 1.0),
    "graph.FLAT_MM": ("cuts.flat_mm", 0.05),
    "graph.FLAT_MERGE_DEG": ("cuts.flat_merge_deg", 4.0),
    "graph.FLAT_SHARD_MM2": ("cuts.flat_shard_mm2", 1.0),
    "graph.FLAT_EXACT_MM": ("cuts.flat_exact_mm", 0.005),
    "graph.FLAT_SAMPLES": ("cuts.flat_samples", 400),
    "graph.OUTLINE_STEP": ("cuts.outline_step", 0.2),
    "graph.OUTLINE_AREA": ("cuts.outline_area", 0.12),
    "graph.OUTLINE_LENGTH": ("cuts.outline_length", 0.15),
    "graph.OUTLINE_SPIN_DEG": ("cuts.outline_spin_deg", 3),
    "graph.OUTLINE_ALTS": ("cuts.outline_alts", 3),
    "graph.OUTLINE_ALT_SHARE": ("cuts.outline_alt_share", 1.5),
    "graph.OUTLINE_ALT_GAP_DEG": ("cuts.outline_alt_gap_deg", 30),
    "graph.OUTLINE_MATCH": ("cuts.outline_match", 0.015),
    "graph.OUTLINE_EXACT": ("cuts.outline_exact", 0.003),
    "graph.COVER_LIFT": ("cuts.cover_lift", 0.3),
    "graph.COVER_SHARE": ("cuts.cover_share", 0.5),
    "graph.FACE_CONNECTOR_MM": ("cuts.face_connector_mm", 1.0),
    "graph.CUT_MATCH": ("cuts.cut_match", 0.03),
    "graph.CUT_WEIGHT": ("cuts.cut_weight", 1.5),
    "graph.CUT_BITE": ("evidence.audit_depth", 0.8999999999999999),
    "graph.SAVED_TURN_DEG": ("cuts.saved_turn_deg", 2.0),
    "graph.SAVED_TURN_WEIGHT": ("cuts.saved_turn_weight", 0.5),
    "graph.SEAT_MATCH": ("cuts.seat_match", 0.12),
    "graph.SEAT_AREA": ("cuts.seat_area", 0.3),
    "graph.SEAT_LENGTH": ("cuts.seat_length", 0.35),
    "graph.MET_PLANE_MM": ("cuts.met_plane_mm", 1.0),
    "graph.MET_CENTRE": ("cuts.met_centre", 0.25),
    "graph.MET_AREA": ("cuts.met_area", 0.5),
    "graph.MET_WEIGHT": ("cuts.met_weight", 0.8),
    "graph.MET_SHARE": ("cuts.met_share", 0.5),
    "graph.FINGERPRINT_MATCH": ("cuts.fingerprint_match", 0.004),
    "graph.FINGERPRINT_MM2": ("cuts.fingerprint_mm2", 200.0),
    "graph.FINGERPRINT_RIVAL": ("cuts.fingerprint_rival", 3.0),
    "graph.SEAT_SPINS_KEEP": ("cuts.seat_spins_keep", 3),
    "graph.SEAT_SPIN_SAME_DEG": ("cuts.seat_spin_same_deg", 2.0),
    "graph.PRINT_FACE_WEIGHT": ("cuts.print_face_weight", 0.2),
    "graph.PRINT_FACE_DEG": ("cuts.print_face_deg", 5.0),
    "graph.PRINT_FACE_MM": ("cuts.print_face_mm", 0.3),
    "graph.EXTENT_STEPS": ("cuts.extent_steps", 8),
    "graph.EXTENT_MM": ("cuts.extent_mm", 0.25),
    "graph.EXTENT_HALVINGS": ("cuts.extent_halvings", 9),
    "graph.ROOT_TOUCH_MM": ("layout.root_touch_mm", 1.0),
    "graph.SUNK_SHARE": ("layout.sunk_share", 0.5),
    "graph.INLAY_SUNK": ("layout.inlay_sunk", 0.75),
    "graph.JOINED_SHARED": ("layout.joined_shared", 0.05),
    "graph.SUNK_MOVE": ("layout.sunk_move", 1.5),
    "graph.LAYOUT_HEIGHT_MIN": ("layout.layout_height_min", 5),
    "graph.LAYOUT_HEIGHT_TOL": ("layout.layout_height_tol", 0.1),
    "graph.LAYOUT_LEVELS": ("layout.layout_levels", 3),
    "graph.LAYOUT_LEVEL_GAP": ("layout.layout_level_gap", 0.05),
    "graph.LAYOUT_TURN_DEG": ("layout.layout_turn_deg", 5.0),
    "graph.LAYOUT_TURN_WEIGHT": ("layout.layout_turn_weight", 0.5),
    "graph.LAYOUT_KEPT_SHARE": ("layout.layout_kept_share", 0.8),
    "graph.LAYOUT_KEPT_MIN": ("layout.layout_kept_min", 3),
    "graph.LAYOUT_KEPT_DEG": ("layout.layout_kept_deg", 20.0),
    "graph.COLLIDE_SHARE": ("tree.collide_share", 0.02),
    "graph.INNER_TRIES": ("tree.inner_tries", 4000),
    "graph.INNER_KEEP": ("tree.inner_keep", 600),
    "graph.INNER_ROUNDS": ("tree.inner_rounds", 4),
    "graph.INNER_MIN": ("tree.inner_min", 50),
    "graph.SEAT_TOUCH_MM": ("tree.seat_touch_mm", 1.0),
    "graph.SEAT_OVERLAP": ("tree.seat_overlap", 0.25),
    "graph.FOREST_BEAM": ("tree.forest_beam", 12),
    "graph.PROOF_BEAM": ("tree.proof_beam", 4),
    "graph.AGREE_BEAM": ("tree.agree_beam", 4),
    "graph.SUB_BEAM": ("tree.sub_beam", 4),
    "graph.ATTACH_WEIGHT": ("tree.attach_weight", 0.5),
    "graph.AGREE_WEIGHT": ("tree.agree_weight", 0.25),
    "graph.AGREE_MM": ("tree.agree_mm", 1.0),
    "graph.AGREE_DEG": ("tree.agree_deg", 5.0),
    "graph.NAME_WEIGHT": ("tree.name_weight", 0.1),
    "graph.NAME_CAP": ("tree.name_cap", 2),
    "graph.CONTACT_SAME_MM": ("tree.contact_same_mm", 1.0),
    "graph.CONTACT_SAME_DEG": ("tree.contact_same_deg", 10.0),
    "graph.CONTACT_SAME_SURFACE": ("tree.contact_same_surface", 0.9),
    "graph.REST_DISTINCT": ("tree.rest_distinct", 1.25),
    "graph.REST_SAME_MM": ("tree.rest_same_mm", 1.0),
    "graph.AMBIGUOUS_MARGIN": ("tree.ambiguous_margin", 0.5),
    "graph.AMBIGUOUS_MM": ("tree.ambiguous_mm", 2.0),
    "graph.AMBIGUOUS_SETTLES": ("tree.ambiguous_settles", 4),
    "graph.TWIN_DIFF": ("tree.twin_diff", 0.12),
    "graph.TWIN_BONUS": ("tree.twin_bonus", 1.0),
    "graph.SOLID": ("tree.solid", 0.8),
    "graph.TRUSTED_JOINT": ("tree.trusted_joint", 2.0),
    "graph.PLUG_FILL": ("tree.plug_fill", 0.1),
    "graph.SPARE_NEAR": ("tree.spare_near", 0.025),
    "graph.SPARE_SHARE": ("tree.spare_share", 0.8),
    "graph.SPARE_ISOTROPIC": ("tree.spare_isotropic", 0.1),
    "graph.SPARE_TURNS": ("tree.spare_turns", 120),
    "graph.SPARE_REFINE": ("tree.spare_refine", [3, 20]),
    "recess.MAX_PATH_BLOCKED": ("pockets.max_path_blocked", 0.05),
    "recess.MAX_OCCUPIED": ("pockets.max_occupied", 0.005),
    "rigid.AMBIGUITY_MARGIN": ("placement.ambiguity_margin", 0.02),
    "rigid.RECESS_TRIALS": ("placement.recess_trials", 8),
    "rigid.MIN_RECESS_FILL": ("placement.min_recess_fill", 0.3),
    "rigid.BASINS": ("placement.basins", 300),
    "rigid.TIER1_BATCH": ("placement.tier1_batch", 30),
    "rigid.TIER2": ("placement.tier2", 30),
    "rigid.TIE": ("placement.tie", 0.01),
    "rigid.SAVED_CONTACT_RATIO": ("placement.saved_contact_ratio", 0.5),
    "rigid.MIN_SEAT_CONTACT": ("placement.min_seat_contact", 0.02),
    "rigid.SYMMETRY_MIN_SPAN": ("placement.symmetry_min_span", 0.3),
    "rigid.PIECE_SAMPLES": ("placement.piece_samples", 20000),
    "grouped.MAX_INTERGROUP_DEPTH_MM": ("placement.max_intergroup_depth_mm", 1.0),
    "grouped.MAX_INTERGROUP_FRACTION": ("placement.max_intergroup_fraction", 0.01),
    "grouped.JOINED_SPOT": ("placement.joined_spot", 0.001),
    "grouped.JOINED_SHARED": ("placement.joined_shared", 0.05),
    "solver.CONTACT_TOL": ("placement.contact_tol", 0.4),
    "solver.DEEP_TOL": ("placement.deep_tol", 0.3),
    "contact.CLIP_STEPS": ("placement.clip_steps", 24),
    "contact.NO_CAP_REACH": ("placement.no_cap_reach", 2.0),
    "cut_connectors.ALIGNED_MM": ("placement.aligned_mm", 0.25),
    "cut_connectors.ALIGNED_DEG": ("placement.aligned_deg", 1.5),
    "cut_connectors.ACCEPT_MM": ("placement.accept_mm", 0.5),
    "cut_connectors.ACCEPT_DEG": ("placement.accept_deg", 3.0),
    "rigid.BRIDGE_TOUCH": ("bridges.bridge_touch", 1.0),
    "rigid.BRIDGE_REACH": ("bridges.bridge_reach", 1.5),
    "rigid.BRIDGE_CANDIDATES": ("bridges.bridge_candidates", 20000),
    "rigid.BRIDGE_SEEDS": ("bridges.bridge_seeds", 6),
    "rigid.BRIDGE_SCREEN_CANDIDATES": ("bridges.bridge_screen_candidates", 2500),
    "rigid.BRIDGE_SCREEN_SEEDS": ("bridges.bridge_screen_seeds", 2),
    "rigid.BRIDGE_SCREEN_KEEP": ("bridges.bridge_screen_keep", 4),
    "rigid.BRIDGE_PATCH": ("bridges.bridge_patch", 0.5),
    "rigid.BRIDGE_ELONGATION": ("bridges.bridge_elongation", 3.0),
    "rigid.BRIDGE_END_ZONE": ("bridges.bridge_end_zone", 0.15),
    "rigid.SHIELD_DEPTH": ("bridges.shield_depth", 0.3),
    "saved.KEY_TOL": ("saved.key_tol", 0.05),
    "saved.CONTACT_TOL": ("saved.contact_tol", 0.5),
    "saved.SRC_MIN": ("saved.src_min", 3),
    "saved.SRC_COVER": ("saved.src_cover", 0.6),
    "saved.SRC_INLAY": ("saved.src_inlay", 0.02),
    "saved.SRC_SAME": ("saved.src_same", 0.001),
    "saved.SAME_TURN": ("saved.same_turn", 0.001),
    "saved.SHARED_KNIT": ("saved.shared_knit", 2),
    "saved.SHARED_OVERLAP": ("saved.shared_overlap", 0.4),
    "saved.SHARED_CENTRED": ("saved.shared_centred", 0.05),
    "saved.SHARED_SPAN": ("saved.shared_span", 0.5),
    "saved.SHARED_INTERIOR": ("saved.shared_interior", 20000),
    "saved.LOOSE_WITHIN": ("saved.loose_within", 0.5),
    "saved.REG_RANGE": ("saved.reg_range", 40.0),
    "saved.REG_COARSE": ("saved.reg_coarse", [4.0, 2.2]),
    "saved.REG_FINE": ("saved.reg_fine", [1.0, 0.4]),
    "saved.REG_SEATED": ("saved.reg_seated", 0.1),
    "saved.REG_NEAR": ("saved.reg_near", 1.0),
    "saved.REG_INSIDE": ("saved.reg_inside", 0.005),
    "saved.REG_GAIN": ("saved.reg_gain", 2.0),
    "saved.REG_SHARP": ("saved.reg_sharp", 0.9),
    "saved.REG_DEEP": ("saved.reg_deep", 10.0),
    "saved.REG_FREE_RANGE": ("saved.reg_free_range", 60.0),
    "saved.REG_FREE_SNUG": ("saved.reg_free_snug", 0.25),
    "saved.REG_FREE_AREA": ("saved.reg_free_area", 2000.0),
    "saved.REG_FREE_DISTINCT": ("saved.reg_free_distinct", 0.8),
    "saved.REG_FREE_PEAKS": ("saved.reg_free_peaks", 10),
    "saved.REG_FREE_NEIGHBOUR": ("saved.reg_free_neighbour", 1.75),
    "saved.REG_SAMPLES": ("saved.reg_samples", 6000),
    "saved.REG_COARSE_SAMPLES": ("saved.reg_coarse_samples", 1500),
    "saved.REG_FREE_COARSE_SAMPLES": ("saved.reg_free_coarse_samples", 500),
    "saved.REG_PRUNE": ("saved.reg_prune", 3.0),
    "saved.PARKED_SPOT_MM": ("saved.parked_spot_mm", 1.0),
    "saved.PARKED_OVERLAP": ("saved.parked_overlap", 0.05),
    "plates.PLATE_GAP_MM": ("saved.plate_gap_mm", 0.5),
    "plates.PLATE_BED_MM": ("saved.plate_bed_mm", 0.2),
    "saved.PARKED_DEPTH": ("saved.parked_depth", 0.5),
    "saved.SRC_OVERLAP": ("saved.src_overlap", 0.2),
    "fit.FIT_VOXEL": ("fit.fit_voxel", 0.75),
    "fit.FIT_OVERLAP": ("fit.fit_overlap", 3.0),
    "fit.FIT_PEAKS": ("fit.fit_peaks", 48),
    "fit.FIT_APART": ("fit.fit_apart", 2.0),
    "fit.FIT_QUICK": ("fit.fit_quick", 1500),
    "fit.FIT_KEEP": ("fit.fit_keep", 8),
    "fit.FIT_STEPS": ("fit.fit_steps", [0.25, 0.125]),
    "fit.FIT_SAME_MM": ("fit.fit_same_mm", 0.5),
    "fit.FIT_SAMPLES": ("fit.fit_samples", 6000),
    "fit.FIT_CONTACT_MM": ("fit.fit_contact_mm", 0.3),
    "fit.FIT_DEEP_MM": ("fit.fit_deep_mm", 0.5),
    "fit.FIT_CORE_MM": ("fit.fit_core_mm", 0.4),
    "fit.FIT_WORKERS": ("fit.fit_workers", 2),
    "fit.FIT_HALF_MM2": ("fit.fit_half_mm2", 200.0),
    "fit.FIT_MAX_CELLS": ("fit.fit_max_cells", 48000000),
    "fit.FIT_TOTAL_CELLS": ("fit.fit_total_cells", 4000000000),
    "saved.BURIED": ("saved.buried", 0.9),
    "whole.STAND_TILT_DEG": ("whole.stand_tilt_deg", 45.0),
    "whole.BARE_MIN_MM2": ("whole.bare_min_mm2", 40.0),
    "whole.BARE_REACH_MM": ("whole.bare_reach_mm", 1.0),
    "whole.BARE_SHARE": ("whole.bare_share", 0.7),
    "whole.BARE_SAMPLES": ("whole.bare_samples", 30000),
    "whole.BARE_MIN_FACES": ("whole.bare_min_faces", 20),
    "whole.CUT_SAMPLES": ("whole.cut_samples", 3000),
    "whole.CUT_FACE_DENSITY": ("whole.cut_face_density", 1.0),
    "whole.REST_SAME": ("whole.rest_same", 0.98),
    "whole.REST_NEAR_MM": ("whole.rest_near_mm", 2.0),
    "pipeline.LEVEL_DEG": ("whole.level_deg", 1.0),
    "photos.PHOTO_SIZE": ("photos.photo_size", 320),
    "photos.PHOTO_FIT_SIZE": ("photos.photo_fit_size", 128),
    "photos.PHOTO_SILHOUETTE": ("photos.photo_silhouette", 0.3),
    "photos.PHOTO_MIN_SCORE": ("photos.photo_min_score", 0.35),
    "photos.PHOTO_MIN_PIXELS": ("photos.photo_min_pixels", 50),
    "photos.PHOTO_COLOUR_REACH": ("photos.photo_colour_reach", 60),
    "photos.PHOTO_LIGHTNESS": ("photos.photo_lightness", 0.4),
    "photos.PHOTO_SAME_COLOUR": ("photos.photo_same_colour", 12),
    "photos.PHOTO_MAX_COVER": ("photos.photo_max_cover", 0.6),
    "photos.PHOTO_STRETCH": ("photos.photo_stretch", 3.0),
    "photos.PHOTO_SAMPLES": ("photos.photo_samples", 12000),
    "photos.PHOTO_TURN_STEP": ("photos.photo_turn_step", 15),
    "photos.PHOTO_TILTS": ("photos.photo_tilts", [0, 15, 30]),
    "photos.PHOTO_REFINE": ("photos.photo_refine", 4),
    "photos.PHOTO_UPS": ("photos.photo_ups", [0, 2]),
    "photos.PHOTO_ALT_REFINE": ("photos.photo_alt_refine", 120),
    "pipeline.PHOTO_FAVOUR_MIN": ("photos.photo_favour_min", 2),
}
# params that are new names for a constant's parts: a slide range, angles kept in degrees
SPLIT = {"joints.mate_slide_mm", "joints.mate_slide_step", "joints.tip_align_deg", "evidence.seat_max_turn_deg"}


def read(params, path):
    group, name = path.split(".")
    return getattr(getattr(params, group), name)


def groups_read(roots):
    """The params groups the assembly functions ``roots`` read (graph.py's, or ``module:name``), transitively through
    the assembly modules' functions and classes: every ``HANDLE.param`` read of a module-level
    ``HANDLE = group(...)`` (static, by name)."""
    folder = Path(graph.__file__).parent
    mods = {f.stem: ast.parse(f.read_text()) for f in sorted(folder.glob("*.py"))}
    defs, handles, imports = {}, collections.defaultdict(dict), collections.defaultdict(dict)
    for m, tree in mods.items():
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs[(m, n.name)] = n
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and getattr(n.value.func, "id", None) == "group"):
                handles[m][n.targets[0].id] = n.value.args[0].value
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module in mods:
                for a in n.names:
                    imports[m][a.asname or a.name] = (n.module, a.name)

    def resolve(m, name):
        while (m, name) not in defs and name in imports[m]:
            m, name = imports[m][name]
        return (m, name) if (m, name) in defs else None
    seen, found, todo = set(), set(), [tuple(r.split(":")) if ":" in r else ("graph", r) for r in roots]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        for n in ast.walk(defs[key]):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in handles[key[0]]:
                found.add(handles[key[0]][n.value.id])
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and (r := resolve(key[0], n.id)):
                todo.append(r)
    return found


class DefaultTests(unittest.TestCase):
    def test_the_defaults_are_the_former_constants(self):
        for name, (path, value) in OLD.items():
            got = read(DEFAULT, path)
            if isinstance(value, list):
                self.assertEqual(np.asarray(got).tolist(), value, name)
            else:
                self.assertEqual(got, value, name)                 # exactly: bit-identical results
                self.assertIs(type(value) is int, isinstance(got, int) and not isinstance(got, bool), name)

    def test_every_param_was_a_constant(self):
        every = {f"{g}.{f.name}" for g in GROUPS for f in fields(getattr(DEFAULT, g))}
        self.assertEqual(every - {path for path, _ in OLD.values()}, SPLIT)

    def test_the_former_names_still_read_the_defaults(self):
        self.assertEqual(graph.SOLID, DEFAULT.tree.solid)
        self.assertEqual(graph.TRUSTED_JOINT, DEFAULT.tree.trusted_joint)
        self.assertEqual(graph.CUT_MATCH, 2 * DEFAULT.cuts.outline_match)
        self.assertEqual(rigid.BRIDGE_REACH, DEFAULT.bridges.bridge_reach)
        self.assertEqual(saved.REG_RANGE, DEFAULT.saved.reg_range)
        self.assertEqual(photos.PHOTO_SIZE, DEFAULT.photos.photo_size)

    def test_the_defaults_are_in_force_unless_others_are_put_in_force(self):
        changed = DEFAULT.with_changes(rods={"rod_reach": 2.0})
        self.assertIs(active(), DEFAULT)
        with using(changed):
            self.assertEqual(graph.ROD.rod_reach, 2.0)
            with using(DEFAULT):
                self.assertEqual(graph.ROD.rod_reach, 1.5)
            self.assertIs(active(), changed)
        self.assertIs(active(), DEFAULT)
        with self.assertRaises(AttributeError):
            graph.ROD.rod_reach = 3.0


class JsonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, data) -> Path:
        path = self.dir / "params.json"
        path.write_text(json.dumps(data))
        return path

    def test_a_round_trip_keeps_every_param(self):
        p = DEFAULT.with_changes(rods={"rod_reach": 2.0}, features={"port_radii": (1.0, 2.5)},
                                 tree={"forest_beam": 16})
        back = GraphParams.from_json(self.write(json.loads(p.to_json())))
        self.assertEqual(back, p)
        self.assertEqual(back.digest(), p.digest())
        self.assertEqual(GraphParams.from_json(self.write(json.loads(DEFAULT.to_json()))), DEFAULT)
        p.to_json(self.dir / "saved.json")
        self.assertEqual(GraphParams.from_json(self.dir / "saved.json"), p)

    def test_missing_keys_take_the_defaults(self):
        p = GraphParams.from_json(self.write({"rods": {"rod_reach": 2}}))
        self.assertEqual(p.rods.rod_reach, 2.0)
        self.assertIsInstance(p.rods.rod_reach, float)           # 2 and 2.0 are one value, one hash
        self.assertEqual(p.digest(), DEFAULT.with_changes(rods={"rod_reach": 2.0}).digest())
        self.assertEqual(p.with_changes(rods={"rod_reach": 1.5}), DEFAULT)
        self.assertEqual(GraphParams.from_json(self.write({})), DEFAULT)

    def test_an_unknown_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rods.rod_rech"):
            GraphParams.from_json(self.write({"rods": {"rod_rech": 2.0}}))
        with self.assertRaisesRegex(ValueError, "rod"):
            GraphParams.from_json(self.write({"rod": {"rod_reach": 2.0}}))

    def test_a_value_of_the_wrong_kind_is_rejected(self):
        for bad in ({"tree": {"forest_beam": 2.5}}, {"rods": {"rod_reach": "far"}}, {"rods": {"rod_reach": True}},
                    {"features": {"grip_fit": [1.0]}}, {"features": {"port_radii": []}}, {"tree": {"solid": None}},
                    {"rods": {"rod_reach": float("nan")}}, {"rods": [1]}):
            with self.assertRaises(ValueError, msg=bad):
                GraphParams.from_dict(bad)

    def test_a_value_outside_its_domain_is_rejected(self):
        for bad in ({"joints": {"coarse_spin": 0}}, {"joints": {"coarse_slide": 0}}, {"features": {"shaft_step": -1}},
                    {"tree": {"forest_beam": 0}}, {"evidence": {"seat_bands": [1.0, -0.5]}},
                    {"rods": {"rod_reach": -2.0}}, {"contact": {"contact_grid": 0}},
                    {"saved": {"reg_coarse": [0, 2.2]}},
                    {"saved": {"reg_fine": [0.0, 0.4]}}, {"cuts": {"outline_spin_deg": 0}},
                    {"cuts": {"outline_match": 0}}, {"evidence": {"seat_bands": [2.0, 0]}},
                    {"joints": {"scout_bands": [0.0]}}, {"contact": {"contact_bands": [1.0, 0.0]}},
                    {"evidence": {"support_mm2": 0}}, {"photos": {"photo_ups": [0, 6]}}):
            with self.assertRaises(ValueError, msg=bad):
                GraphParams.from_dict(bad)
        self.assertEqual(GraphParams.from_dict({"evidence": {"collide_depth": 0}}).evidence.collide_depth, 0.0)
        self.assertEqual(GraphParams.from_dict({"saved": {"reg_fine": [1.0, 0]}}).saved.reg_fine, (1.0, 0.0))
        # an index or a list element takes the list's one domain whatever its position; a threshold may be 0
        photos_ = GraphParams.from_dict({"photos": {"photo_ups": [2, 0], "photo_tilts": [15, 0],
                                                    "photo_colour_reach": 0}})
        self.assertEqual((photos_.photos.photo_ups, photos_.photos.photo_tilts, photos_.photos.photo_colour_reach),
                         ((2, 0), (15, 0), 0))
        for bad in ({"photos": {"photo_ups": [-1]}}, {"photos": {"photo_ups": [2, 0, 6]}},
                    {"photos": {"photo_min_pixels": 0}}, {"photos": {"photo_favour_min": 0}}):
            with self.assertRaises(ValueError, msg=bad):
                GraphParams.from_dict(bad)

    def test_every_divisor_stride_and_table_index_stays_in_its_domain(self):
        # a param the engine divides by, strides a search by or indexes a fixed table with must be bounded when a
        # file is loaded (params.POSITIVE, a *step* or *band* name, params.MAXIMUM), not raise mid-run
        divisors, indices = _engine_reads()
        self.assertTrue(divisors and indices)
        for key, where in divisors.items():
            value = _param(key)
            field = key.split(".", 1)[1]
            if isinstance(value, int):
                self.assertGreaterEqual(value, 1, f"{key} divides or strides at {where}")
                self.assertNotIn(key.split("[", 1)[0], params.MAY_BE_ZERO, f"{key} divides or strides at {where}")
            else:
                self.assertTrue("step" in field or "band" in field or key in params.POSITIVE,
                                f"{key} divides or strides at {where}")
        for key, where in indices.items():
            self.assertIn(key.split("[", 1)[0], params.MAXIMUM, f"{key} indexes a table at {where}")
        self.assertEqual(params.MAXIMUM["photos.photo_ups"], len(photos.UPS) - 1)
        for key in params.POSITIVE | set(params.MAXIMUM) | params.MAY_BE_ZERO:
            _param(key)  # a real field (or element), not a derived property

    def test_the_file_comes_from_the_argument_else_the_environment(self):
        env = self.write({"tree": {"forest_beam": 20}})
        other = self.dir / "other.json"
        other.write_text(json.dumps({"tree": {"forest_beam": 8}}))
        with patch.dict(os.environ, {ENV: str(env)}):
            self.assertEqual(GraphParams.resolve().tree.forest_beam, 20)
            self.assertEqual(GraphParams.resolve(str(other)).tree.forest_beam, 8)
        with patch.dict(os.environ, {ENV: ""}):
            self.assertIs(GraphParams.resolve(), DEFAULT)

    def test_the_report_records_the_hash_and_any_changes(self):
        self.assertEqual(DEFAULT.record(), {"hash": DEFAULT.digest(), "default": True})
        p = DEFAULT.with_changes(tree={"forest_beam": 16})
        r = p.record()
        self.assertEqual((r["hash"], r["default"], r["changed"]), (p.digest(), False, {"tree": {"forest_beam": 16}}))
        self.assertEqual(GraphParams.from_dict(r["values"]), p)
        self.assertNotEqual(p.digest(), DEFAULT.digest())


class CacheKeyTests(unittest.TestCase):
    def keys(self, **changes):
        with using(DEFAULT.with_changes(**changes) if changes else DEFAULT):
            return {kind: graph.params_key(kind) for kind in graph.CACHE_GROUPS}

    def test_a_changed_param_changes_only_the_keys_that_read_it(self):
        base = self.keys()
        cases = {"joints": ({"max_pairings": 13}, {"mate"}),
                 "features": ({"port_max_depth": 10.0}, {"features", "mate"}),
                 "pockets": ({"max_occupied": 0.01}, {"features", "mate"}),
                 "evidence": ({"lined_mm": 0.5}, {"mate", "contact", "fit"}),
                 "contact": ({"contact_grid": 3.0}, {"contact"}),
                 "fit": ({"fit_peaks": 12}, {"fit"}),
                 "tree": ({"forest_beam": 16}, {"fit"}),
                 "cuts": ({"outline_match": 0.02}, set()),
                 "placement": ({"tie": 0.02}, set())}
        for g, (change, hit) in cases.items():
            got = self.keys(**{g: change})
            self.assertEqual({k for k in base if got[k] != base[k]}, hit, g)

    def test_each_cached_computation_reads_only_the_groups_its_key_holds(self):
        cached = {"features": ["ports", "pegs", "_piece_pegs", "rings", "shafts"], "mate": ["mate"],
                  "contact": ["contact_candidates"], "fit": ["fit:pair_places", "_inner_of"]}
        for kind, roots in cached.items():
            self.assertLessEqual(groups_read(roots), set(graph.CACHE_GROUPS[kind]), kind)

    def test_the_disk_cache_misses_under_other_params(self):
        with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, {"P3D_GRAPH_CACHE": cache}):
            calls = []

            def compute():
                calls.append(1)
                return len(calls)
            for p in (DEFAULT, DEFAULT, DEFAULT.with_changes(joints={"mate_keep": 30}),
                      DEFAULT.with_changes(tree={"forest_beam": 16})):
                with using(p):
                    graph._disk_cache("mate", (graph.SCORE_VERSION, graph.params_key("mate"), "pair"), compute)
            self.assertEqual(len(calls), 2)         # the default twice and the tree change hit; the joint change misses

    def test_the_feature_cache_misses_under_other_feature_params(self):
        part, socket = box((30, 30, 20)), box((8, 8, 12), origin=(11, 11, 10))     # a 10 mm deep socket
        def read():
            return [(round(p.radius, 2), round(p.depth, 2)) for p in graph.ports(part, cutters=(socket,))]
        found = read()
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0][1], 9.0)
        with using(DEFAULT.with_changes(features={"port_max_depth": 5.0})):    # deeper: read as a hole's neck
            shallower = read()
        self.assertNotEqual(shallower, found)
        self.assertEqual(read(), found)                  # each set of params keeps its own entry


class ReachTests(unittest.TestCase):
    """A changed param reaches the code that reads it."""

    def test_a_rod_is_judged_by_the_elongation_in_force(self):
        stub = box((2, 2, 5))                                      # 2.5 times longer than wide
        sample = graph.boundary_samples(stub, (), 2000, seed=3)
        self.assertIsNone(graph.rod_axis(sample))                 # under the default 3.0
        with using(DEFAULT.with_changes(rods={"rod_elongation": 2.0})):
            self.assertIsNotNone(graph.rod_axis(sample))

    def test_the_cut_face_floor_follows_its_params(self):
        area = box((40, 40, 40)).area
        self.assertEqual(graph.cut_face_min(area), DEFAULT.cuts.flat_min_mm2)
        with using(DEFAULT.with_changes(cuts={"flat_min_mm2": 60.0})):
            self.assertEqual(graph.cut_face_min(area), 60.0)

    def test_worker_threads_read_the_params_in_force(self):
        p = DEFAULT.with_changes(tree={"forest_beam": 16})
        with using(p):
            seen = rigid.pmap(lambda _: active(), list(range(8)))
        self.assertTrue(all(x is p for x in seen))

    def test_an_assembly_runs_under_its_params_and_reports_them(self):
        p = DEFAULT.with_changes(placement={"tie": 0.02})
        with tempfile.TemporaryDirectory() as tmp:
            path = write_bambu_like_3mf(Path(tmp) / "synthetic.3mf")
            seen = []
            real = __import__("p3d.assembly.grouped", fromlist=["assemble_grouped"]).assemble_grouped

            def spy(*a, **k):
                seen.append(active())
                return real(*a, **k)
            with patch("p3d.assembly.grouped.assemble_grouped", spy):
                out = pipeline.assemble_project(str(path), str(Path(tmp) / "o"), preview=False, log=lambda *a: None,
                                                params=p)
            on_disk = json.loads((Path(tmp) / "o" / "assembly-report.json").read_text())
        self.assertTrue(seen and all(x is p for x in seen))
        self.assertIs(active(), DEFAULT)
        self.assertEqual(out["params"]["hash"], p.digest())
        self.assertEqual(on_disk["params"]["changed"], {"placement": {"tie": 0.02}})


class CliTests(unittest.TestCase):
    def test_assemble_takes_a_params_file_and_rejects_an_unknown_key(self):
        from p3d.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "good.json", Path(tmp) / "bad.json"
            good.write_text(json.dumps({"tree": {"forest_beam": 16}}))
            bad.write_text(json.dumps({"tree": {"forest_bean": 16}}))
            seen = {}

            def fake(*a, **k):
                seen.update(k)
                return {"accepted": True, "status": "solved"}
            with patch("p3d.assembly.pipeline.assemble_project", fake), patch("sys.stdout"):
                self.assertEqual(main(["assemble", "x.3mf", "--out", tmp, "--params", str(good)]), 0)
                self.assertEqual(seen["params"].tree.forest_beam, 16)
                with patch("sys.stderr"):
                    self.assertEqual(main(["assemble", "x.3mf", "--out", tmp, "--params", str(bad)]), 2)
                seen.clear()
                with patch.dict(os.environ, {ENV: str(good)}):
                    self.assertEqual(main(["assemble", "x.3mf", "--out", tmp]), 0)
                self.assertEqual(seen["params"].tree.forest_beam, 16)

def _param(key):
    """The default of ``group.field`` or ``group.field[i]``; raises when it names no field."""
    group, name = key.split(".", 1)
    name, _, index = name.partition("[")
    if name not in {f.name for f in fields(getattr(DEFAULT, group))}:
        raise AssertionError(f"{key} is not a field")
    value = getattr(getattr(DEFAULT, group), name)
    return value[int(index[:-1])] if index else value


def _own_nodes(scope):
    """The nodes of a module or function, not those of the functions and classes defined inside it."""
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(n))


BARE = (ast.Attribute, ast.Subscript, ast.Name, ast.IfExp)  # expressions that read a param as it is


def _bindings(body, refs):
    """Names bound in ``body`` to a param read ({name: sorted keys}, through ``refs``) and names bound otherwise.
    Only a bare read binds (``x = EVID.seat_bands``, ``for b in bands``, ``x = A.a if c else x``, a tuple unpacked
    element by element, a generator of tuples unpacked by its loop); anything computed is another binding."""
    bound, other = {}, set()
    for n in body:
        if isinstance(n, (ast.For, ast.comprehension)):
            if isinstance(n.target, ast.Tuple) and isinstance(n.iter, ast.GeneratorExp) \
                    and isinstance(n.iter.elt, ast.Tuple) and len(n.iter.elt.elts) == len(n.target.elts):
                pairs = [(t, refs(e) if isinstance(e, ast.Name) else [])
                         for t, e in zip(n.target.elts, n.iter.elt.elts)]
            elif isinstance(n.target, ast.Name) and isinstance(n.iter, BARE):
                pairs = [(n.target, refs(n.iter))]
            else:
                pairs = [(n.target, [])]
        elif isinstance(n, ast.Assign) and len(n.targets) == 1:
            bare = isinstance(n.value, BARE)
            if isinstance(n.targets[0], ast.Tuple):
                found = refs(n.value) if bare else []
                pairs = [(elt, [k for k in found if k.endswith(f"[{e}]")]) for e, elt in enumerate(n.targets[0].elts)]
            else:
                pairs = [(n.targets[0], refs(n.value) if bare else [])]
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            pairs = [(n.target, [])]
        else:
            continue
        for target, found in pairs:
            for t in ast.walk(target):
                if isinstance(t, ast.Name):
                    if found and t is target:
                        bound.setdefault(t.id, set()).update(found)
                    else:
                        other.add(t.id)
    return {k: sorted(v) for k, v in bound.items()}, other


def _engine_reads():
    """Params the engine's source reads as a divisor or a ``range``/``arange`` step, and as an index into a table:
    {key: "file:line"} each. Follows module handles (``ROD = group("rods")``), simple aliases in a function
    (``band = EVID.seat_bands[0]``, ``for band in EVID.seat_bands``, ``step, band = SAVED.reg_coarse``), tuple
    elements, and derived properties (``cuts.cut_match`` reads ``cuts.outline_match``)."""
    root = Path(params.__file__).parent
    names = {cls.__name__: group for cls, group in params._GROUP_NAME.items()}
    derived = {}
    for cls in ast.parse((root / "params.py").read_text()).body:
        if isinstance(cls, ast.ClassDef) and cls.name in names:
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and any(getattr(d, "id", "") == "property"
                                                           for d in fn.decorator_list):
                    derived[f"{names[cls.name]}.{fn.name}"] = sorted(
                        {f"{names[cls.name]}.{n.attr}" for n in ast.walk(fn)
                         if isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "self"})

    def expand(key, whole):
        if key in derived:
            return [k for d in derived[key] for k in expand(d, whole)]
        value = _param(key)
        return [f"{key}[{i}]" for i in range(len(value))] if whole and isinstance(value, tuple) else [key]

    divisors, indices = {}, {}
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        handles = {n.targets[0].id: n.value.args[0].value for n in tree.body
                   if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                   and getattr(n.value.func, "id", "") == "group"}
        if not handles:
            continue

        def refs(expr, aliases):
            out = []
            for n in ast.walk(expr):
                if isinstance(n, ast.Name) and n.id in aliases:
                    out += aliases[n.id]
                elif isinstance(n, ast.Attribute) and getattr(n.value, "id", "") in handles:
                    key = f"{handles[n.value.id]}.{n.attr}"
                    hit = [s for s in ast.walk(expr) if isinstance(s, ast.Subscript) and s.value is n
                           and isinstance(s.slice, ast.Constant)]
                    out += [f"{k}[{hit[0].slice.value}]" for k in expand(key, False)] if hit else expand(key, True)
            return out

        for fn in [tree] + [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            body = list(_own_nodes(fn))
            aliases = {}  # a name also bound to anything else is ambiguous and not followed
            for _ in range(len(body)):  # until no alias changes: a binding may read one made further down the body
                found_aliases, other = _bindings(body, lambda e: refs(e, aliases))
                for name in other:
                    found_aliases.pop(name, None)
                if found_aliases == aliases:
                    break
                aliases = found_aliases
            for n in body:
                divides = isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod))
                operands = [n.right] if divides else []
                called = getattr(n.func, "attr", getattr(n.func, "id", "")) if isinstance(n, ast.Call) else ""
                if called in ("arange", "range") and len(n.args) == 3:
                    operands.append(n.args[2])
                for key in (k for o in operands for k in refs(o, aliases)):
                    divisors.setdefault(key, f"{path.name}:{n.lineno}")
                index = n.slice.args[0] if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Call) \
                    and getattr(n.slice.func, "id", "") == "int" and n.slice.args else getattr(n, "slice", None)
                if isinstance(n, ast.Subscript) and isinstance(index, (ast.Name, ast.Attribute, ast.Subscript)):
                    for key in refs(index, aliases):
                        indices.setdefault(key, f"{path.name}:{n.lineno}")
    return divisors, indices


if __name__ == "__main__":
    unittest.main()
