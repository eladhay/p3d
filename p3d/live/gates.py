"""Approval checks retained for compatibility. This distribution has no live printer transport."""

from __future__ import annotations

import sys

READONLY_PHRASE = "APPROVE BAMBU READONLY CAPTURE"


def light_phrase(mode: str) -> str:
    if mode not in ("on", "off"):
        raise ValueError("light mode must be 'on' or 'off'")
    return f"APPROVE BAMBU LIGHT {mode.upper()}"


class ApprovalDenied(PermissionError):
    pass


class Quarantined(RuntimeError):
    """Unavailable operation. Return exit code 69 to a command-line caller."""

    exit_code = 69


def obtain_approval(phrase: str, provided: str | None = None, interactive: bool | None = None) -> str:
    """Return ``phrase`` only if the operator supplied exactly it for THIS call.

    ``provided`` is an explicit value (e.g. from a CLI flag typed by the person). If absent and stdin is a
    TTY, the person is prompted to type the phrase. An agent must never fabricate it: without a human
    typing the phrase, this raises.
    """
    if provided is not None:
        if provided != phrase:
            raise ApprovalDenied("approval phrase does not match this call")
        return phrase
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        raise ApprovalDenied(f"fresh approval required: the person must supply exactly {phrase!r}")
    typed = input(f"Type exactly '{phrase}' to permit ONE network call (anything else aborts): ").strip()
    if typed != phrase:
        raise ApprovalDenied("approval not given")
    return phrase


CAPABILITIES = [
    ("native_slicing_and_artifact_inspection", "offline", "Slicing requires a separately installed slicer"),
    ("saved_state_summary", "offline", "Read local inputs with p3d live-state"),
    *((name, "unavailable", "No printer transport is included") for name in (
        "printer_ams_hms_inventory_task_firmware_reads", "h2c_chamber_lights",
        "exact_h2c_nozzle_mapping", "camera_frame", "print_submission", "pause_resume_cancel",
    )),
]
