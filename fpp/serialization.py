"""JSON-safe scientific records without mutating immutable parameter mappings."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np


def to_jsonable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


NONFINITE_CODES = {"+inf": float("inf"), "-inf": float("-inf"), "nan": float("nan")}


def encode_nonfinite(value):
    """A copy with every non-finite float written as an explicit string code ("+inf", "-inf", "nan"), so that strict JSON
    (``allow_nan=False``, as every manifest is written) can hold an unbounded or undefined estimate (review 2026-11-27).
    Finite values and every other type are unchanged."""
    if isinstance(value, Mapping):
        return {k: encode_nonfinite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode_nonfinite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if v != v:
            return "nan"
        if v in (float("inf"), float("-inf")):
            return "+inf" if v > 0 else "-inf"
        return value
    return value
