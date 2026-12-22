"""Number and transform text for 3MF XML, shared by the writers."""

from __future__ import annotations

import numpy as np


def number(x) -> str:
    """Nine significant digits, as Studio writes them."""
    return f"{x:.9g}"


def number_unsigned_zero(x) -> str:
    """``number``, with ``-0`` written as ``0``."""
    text = f"{float(x):.9g}"
    return "0" if text == "-0" else text


def transform12(m: np.ndarray, fmt=number) -> str:
    """4x4 column-vector matrix -> 3MF 12-value row-vector transform (column-major 3x4, as Studio writes)."""
    return " ".join(fmt(m[r, c]) for c in range(4) for r in range(3))


def matrix16(m: np.ndarray, fmt=number) -> str:
    """4x4 matrix -> Bambu's 16-value ``matrix`` metadata (row by row)."""
    return " ".join(fmt(x) for x in m.reshape(-1))
