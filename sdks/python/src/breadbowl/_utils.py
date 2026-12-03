"""Small helpers shared by the client, the models and the CLI."""

from __future__ import annotations

import email.utils
import hashlib
import json
import re
import time
from collections.abc import Mapping
from typing import Any

__all__ = [
    "compact",
    "query_value",
    "require_str",
    "parse_retry_after",
    "canonical_json",
    "compute_representation_id",
    "REPRESENTATION_ID",
    "REQUEST_ID",
]

REPRESENTATION_ID = re.compile(r"^sha256:[0-9a-f]{64}$")
REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def compact(values: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``None`` values: the contract rejects unknown or null fields, so omitted means default."""
    return {k: v for k, v in values.items() if v is not None}


def query_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def require_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a ``Retry-After`` header (delta-seconds or an HTTP date)."""
    if value is None:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        seconds = when.timestamp() - time.time()
    if seconds != seconds:  # NaN
        return None
    return max(0.0, seconds)


def canonical_json(value: Any) -> str:
    """The contract's ``canonical_json``: sorted keys, no whitespace, non-ASCII escaped."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def compute_representation_id(fields: Mapping[str, Any]) -> str:
    """``Representation.id`` from its fields, as the contract's ``Representation`` schema
    specifies (``format`` defaults to ``breadbowl_representation_v1``)."""
    keys = (
        "model_representation_id",
        "compute_dtype",
        "stored_dtype",
        "slot_schema_version",
        "routing_normalization",
        "value_normalization",
        "dimensions",
    )
    missing = [k for k in keys if k not in fields]
    if missing:
        raise ValueError(f"representation fields missing: {', '.join(missing)}")
    payload = {"format": fields.get("format", "breadbowl_representation_v1")}
    payload.update({k: fields[k] for k in keys})
    digest = hashlib.sha256(canonical_json(payload).encode("ascii")).hexdigest()
    return "sha256:" + digest
