"""Compatibility entry points for a preflight-only distribution."""

from typing import NoReturn

from .gates import Quarantined

QUARANTINE_REASON = "PREFLIGHT ONLY. This build includes no live printer transport."


def quarantined(action: str) -> NoReturn:
    raise Quarantined(f"{action} is unavailable. {QUARANTINE_REASON}")


def readonly_capture(output_dir: str, country=None, approval=None,
                     monitor_seconds=0, monitor_until_layer=0) -> NoReturn:
    quarantined("readonly")


def light(mode: str, country=None, approval=None) -> NoReturn:
    quarantined("light")


def light_fixture_test() -> NoReturn:
    quarantined("light-fixture-test")
