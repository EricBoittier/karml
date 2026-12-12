"""Literature and database reference values for comparison with simulation results.

Sources:

- ``nist-webbook``: NIST Chemistry WebBook (SRD 69). Gas- and condensed-phase thermochemistry,
  phase-change data (boiling and melting points, enthalpies of vaporization and fusion, Antoine
  parameters), ion energetics and tables of vibrational fundamentals.
- ``pubchem``: identifiers, and experimental-property strings (density, viscosity, ...) verbatim.

Every row is returned as the source prints it, with units, method, the citation of the primary
work, the URL and the retrieval time. Nothing is averaged, selected or converted: choosing the
value to compare with is a scientific decision that stays with the caller.

>>> from karml.reference import lookup
>>> record = lookup("67-64-1", source="nist-webbook", sections=["phase"])   # doctest: +SKIP
>>> [(v.value, v.units, v.reference) for v in record.values if v.quantity == "ΔvapH°"]   # doctest: +SKIP
"""

from __future__ import annotations

import re
from typing import Iterable

from karml.reference.records import (
    AmbiguousCompound,
    Compound,
    CompoundNotFound,
    ReferenceLookupError,
    ReferenceRecord,
    ReferenceValue,
    SourceUnavailable,
    VibrationalMode,
)

__all__ = [
    "SOURCES",
    "AmbiguousCompound",
    "Compound",
    "CompoundNotFound",
    "ReferenceLookupError",
    "ReferenceRecord",
    "ReferenceValue",
    "SourceUnavailable",
    "VibrationalMode",
    "filter_values",
    "lookup",
]

SOURCES: tuple[str, ...] = ("nist-webbook", "pubchem")


def lookup(query: str, *, source: str = "nist-webbook", sections: list[str] | None = None, fetch=None) -> ReferenceRecord:
    """Look one compound up at one source. Raises :class:`ReferenceLookupError` subclasses.

    ``query`` is a name or a CAS registry number. ``sections`` applies to the WebBook
    (``gas``, ``condensed``, ``phase``, ``ion``, ``vibrations``; all when ``None``).
    ``fetch`` replaces the HTTP layer (tests, offline use).
    """
    if source == "nist-webbook":
        from karml.reference import nist_webbook

        return nist_webbook.lookup(query, sections=sections, fetch=fetch)
    if source == "pubchem":
        from karml.reference import pubchem

        return pubchem.lookup(query, fetch=fetch)
    raise ValueError(f"unknown source {source!r}; expected one of {list(SOURCES)}")


def filter_values(values: Iterable[ReferenceValue], pattern: str) -> list[ReferenceValue]:
    """Rows whose quantity or table label matches ``pattern`` (regular expression, case-insensitive)."""
    rx = re.compile(pattern, re.IGNORECASE)
    return [v for v in values if rx.search(v.quantity) or rx.search(v.table)]
