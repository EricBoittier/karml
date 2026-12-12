"""Records returned by the reference-data sources. Plain, serializable, no network."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class ReferenceLookupError(RuntimeError):
    """A lookup that produced no usable record. ``payload`` is a structured failure record."""

    kind = "error"

    def __init__(self, message: str, **payload: Any) -> None:
        super().__init__(message)
        self.payload = {"status": self.kind, "message": message, **payload}


class CompoundNotFound(ReferenceLookupError):
    kind = "not_found"


class AmbiguousCompound(ReferenceLookupError):
    """Several compounds match; ``payload['candidates']`` lists them."""

    kind = "ambiguous"


class SourceUnavailable(ReferenceLookupError):
    kind = "unavailable"


@dataclass(frozen=True)
class Compound:
    name: str
    formula: str | None = None
    molecular_weight: float | None = None   # g/mol
    cas: str | None = None
    inchi: str | None = None
    inchikey: str | None = None
    source_id: str | None = None             # identifier at the source (WebBook ID, PubChem CID)


@dataclass(frozen=True)
class ReferenceValue:
    """One row of one table at the source. Nothing is selected, averaged or converted.

    ``value`` and ``uncertainty`` are parsed from ``value_text`` when it is a plain number
    (optionally ``a ± b``); otherwise they are ``None`` and ``value_text`` is all there is.
    ``units`` are the units printed by the source. ``conditions`` holds the other columns of
    the row (for example ``{"Temperature (K)": "300."}``) verbatim.
    """

    quantity: str
    value_text: str
    value: float | None
    uncertainty: float | None
    units: str | None
    section: str                 # e.g. "Phase change data"
    table: str                   # table label at the source
    method: str | None = None
    reference: str | None = None  # short citation as printed ("Majer and Svoboda, 1985")
    citation: str | None = None   # full citation from the source's reference list, when found
    comment: str | None = None
    conditions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VibrationalMode:
    """One row of a 'Vibrational data' table (Shimanouchi-style). Wavenumbers in cm^-1."""

    symmetry: str
    number: int | None
    description: str
    selected_wavenumber: float | None
    rating: str | None
    infrared: str | None         # verbatim, e.g. "1731 VS (gas)"
    raman: str | None
    comment: str | None = None
    reference: str | None = None
    citation: str | None = None


@dataclass(frozen=True)
class ReferenceRecord:
    """Everything one source returned for one compound, with provenance."""

    query: str
    source: str                  # "nist-webbook" | "pubchem"
    source_title: str
    url: str
    retrieved: str               # ISO 8601 UTC time of the HTTP request (cache keeps the original time)
    compound: Compound
    values: tuple[ReferenceValue, ...] = ()
    vibrations: tuple[VibrationalMode, ...] = ()
    notes: tuple[str, ...] = ()
    licence_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"status": "ok", **asdict(self)}
