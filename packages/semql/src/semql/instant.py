"""Time-instant parsing.

``parse_instant`` is a pure utility that the time-partitioned source
routing (``semql.partition``) and the catalog model
(``semql.model.TimePartitionedSource``) both need, and the catalog
model also flows into the spec tree (``semql.spec``). To keep the
import graph a clean DAG the function lives here as a leaf: any
module that needs ISO-8601 instant parsing imports it directly,
without dragging the spec / model dependency chain.

Lives at the top of the dep graph: no semql imports.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime

_SUBMICROSECOND_FRACTION = re.compile(r"[.,][0-9]{6}[0-9]*[1-9]")
_FRACTIONAL_ZERO_OFFSET = re.compile(r"[+-]00(?::?00){0,2}[.,]0*[1-9][0-9]*$")


class InstantPrecisionError(ValueError):
    """An endpoint cannot be represented losslessly by a Python datetime."""


def parse_microsecond_instant(value: str) -> datetime:
    """Parse only endpoints whose fractions survive microsecond conversion.

    Check the original time and offset fractions before fromisoformat silently
    truncates them. Extra trailing zeroes are lossless and remain supported.
    Ordinary backend-owned binds can continue using the original endpoint.
    """
    # CPython also discards a fractional offset when its whole-second part
    # is zero, even when that fraction has only six digits.
    if _SUBMICROSECOND_FRACTION.search(value) or _FRACTIONAL_ZERO_OFFSET.search(value):
        raise InstantPrecisionError("Time endpoint cannot be converted losslessly to microseconds.")
    return parse_instant(value)


def utc_naive_endpoint(value: str) -> str:
    """Make naive endpoints UTC without normalizing backend-owned precision."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return value
    if parsed.tzinfo is not None:
        return value
    try:
        calendar = date.fromisoformat(value)
    except ValueError:
        # Keep every original fractional digit for the backend's own codec.
        return value + "+00:00"
    return calendar.isoformat() + "T00:00:00+00:00"


def parse_instant(value: str) -> datetime:
    """Parse an ISO-8601 time-range endpoint to an aware UTC ``datetime``.

    Range routing is about *instants*, not bytes. ``"2024-01-01"``,
    ``"2024-01-01T00:00:00"`` and ``"2024-01-01T05:00:00+05:00"`` all
    denote the same moment and must compare equal — lexical string
    comparison gets this wrong the instant two endpoints carry different
    UTC offsets or differing precision (the routing bug). Naive
    timestamps are read as UTC so a naive endpoint stays comparable with
    an offset-bearing one; per-cube timezone semantics are tracked
    separately. Raises ``ValueError`` naming the
    offending value if it is not valid ISO-8601.

    >>> parse_instant("2024-01-01")
    datetime.datetime(2024, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)
    """
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"not a valid ISO-8601 datetime: {value!r}") from exc
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


__all__ = [
    "InstantPrecisionError",
    "parse_instant",
    "parse_microsecond_instant",
    "utc_naive_endpoint",
]
