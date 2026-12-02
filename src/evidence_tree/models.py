"""Small shared runtime records and JSON validation helpers."""

from __future__ import annotations

import math
from copy import deepcopy
from enum import Enum
from typing import Any


class VerificationState(str, Enum):
    PREPARED = "prepared"
    ACTIVE = "active"
    SUPPORTED = "supported"
    INCONCLUSIVE = "inconclusive"
    CANCELLED = "cancelled"


def _validate_json(value: Any, path: str = "metadata") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain JSON-compatible values")


def _copy_json(value: Any, path: str = "metadata") -> Any:
    _validate_json(value, path)
    return deepcopy(value)
