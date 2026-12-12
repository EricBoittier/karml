"""NIST Chemistry WebBook (SRD 69): thermochemistry, phase-change and vibrational tables.

The WebBook has no API; this module reads its HTML pages. Parsing (``parse_*``) is pure and
separate from fetching (:func:`lookup`). Every table row is returned as printed, with the
units, method, short citation and, where the page lists it, the full citation.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import quote_plus, urljoin

from karml.reference.records import (
    AmbiguousCompound,
    Compound,
    CompoundNotFound,
    ReferenceRecord,
    ReferenceValue,
    VibrationalMode,
)

BASE = "https://webbook.nist.gov/cgi/cbook.cgi"
SOURCE_TITLE = "NIST Chemistry WebBook, NIST Standard Reference Database Number 69"
LICENCE_NOTE = (
    "Data compilation copyright by the U.S. Secretary of Commerce on behalf of the U.S.A. "
    "Cite the WebBook and the primary reference given with each value."
)

# Section name -> WebBook "Mask" bit (hexadecimal).
SECTIONS: dict[str, int] = {
    "gas": 0x1,            # gas phase thermochemistry
    "condensed": 0x2,      # condensed phase thermochemistry
    "phase": 0x4,          # phase change data (Tboil, Tfus, enthalpy of vaporization, Antoine, ...)
    "ion": 0x20,           # gas phase ion energetics (IE, EA, proton affinity)
    "vibrations": 0x800,   # vibrational and/or electronic energy levels
}
_META_COLUMNS = {"method", "reference", "comment", "comments"}
_CAS = re.compile(r"^\d{2,7}-\d{2}-\d$")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_VALUE = re.compile(rf"^\s*({_NUMBER})\s*(?:±\s*({_NUMBER}))?\s*$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


class _Page(HTMLParser):
    """Collects headings, tables (with their section and label), compound fields and references."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.h1 = ""
        self.section = ""
        self.tables: list[dict] = []
        self.fields: dict[str, str] = {}
        self.references: dict[str, str] = {}
        self.candidates: list[dict[str, str]] = []
        self._capture: list[str] | None = None
        self._capture_tag = ""
        self._table: dict | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._li_depth = 0
        self._li: list[str] | None = None
        self._ref_key: str | None = None
        self._ref: list[str] | None = None
        self._in_refs = False
        self._ol = False
        self._link: dict[str, str] | None = None
        self._skip = 0

    # -- helpers
    def _start_capture(self, tag: str) -> None:
        self._capture, self._capture_tag = [], tag

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        if tag in ("script", "style", "button", "svg"):
            self._skip += 1
        elif tag in ("title", "h1", "h2"):
            self._start_capture(tag)
        elif tag == "table":
            label = attrs.get("aria-label") or attrs.get("summary") or ""
            self._table = {"section": self.section, "label": _clean(label), "rows": [], "header": []}
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            self._cell_is_header = tag == "th"
        elif tag == "li" and self._table is None:
            self._li_depth += 1
            if self._li_depth == 1:
                self._li = []
        elif tag == "ol":
            self._ol = True
        elif tag == "a" and self._ol and self._li is not None:
            self._link = {"href": attrs.get("href") or "", "name": ""}
        elif tag == "span" and self._in_refs and (attrs.get("id") or "").startswith("ref-"):
            self._finish_reference()
            self._ref_key, self._ref = "", []
        elif tag == "br":
            if self._cell is not None:
                self._cell.append(" ")
            if self._ref is not None:
                self._ref.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "button", "svg"):
            self._skip = max(0, self._skip - 1)
        elif tag == self._capture_tag and self._capture is not None:
            text = _clean("".join(self._capture))
            self._capture, self._capture_tag = None, ""
            if tag == "title":
                self.title = text
            elif tag == "h1" and text and "WebBook" not in text:
                self.h1 = text
            elif tag == "h2":
                self._finish_reference()
                self.section = text
                self._in_refs = text == "References"
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(_clean("".join(self._cell)))
            if self._cell_is_header:
                self._row_has_header = True
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if any(self._row):
                self._table["rows"].append((self._row, getattr(self, "_row_has_header", False)))
            self._row, self._row_has_header = None, False
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None
        elif tag == "a" and self._link is not None:
            self._link["name"] = _clean(self._link["name"])
            self._pending_link = self._link
            self._link = None
        elif tag == "li" and self._li_depth:
            self._li_depth -= 1
            if self._li_depth == 0 and self._li is not None:
                text = _clean("".join(self._li))
                pending = getattr(self, "_pending_link", None)
                if self._ol and pending and "ID=" in pending["href"]:
                    formula = re.search(r"\(([^()]*)\)\s*$", text)
                    self.candidates.append({"name": pending["name"], "formula": formula.group(1) if formula else "", "href": pending["href"]})
                elif ":" in text and not self._in_refs:
                    key, _, value = text.partition(":")
                    self.fields.setdefault(_clean(key), _clean(value))
                self._li, self._pending_link = None, None
        elif tag == "ol":
            self._ol = False

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._capture is not None:
            self._capture.append(data)
        if self._cell is not None:
            self._cell.append(data)
        elif self._li is not None:
            self._li.append(data)
        if self._link is not None:
            self._link["name"] += data
        if self._ref is not None and self._table is None:
            self._ref.append(data)

    def _finish_reference(self) -> None:
        if self._ref is not None:
            text = _clean("".join(self._ref))
            # "Shimanouchi, 1972 Shimanouchi, T., Tables of ... [all data]"
            text = re.sub(r"\s*\[all data\]\s*$", "", text)
            match = re.match(r"^(.*?,\s*\d{4}(?:,\s*\d+)?)\s+(.*)$", text)
            if match:
                self.references.setdefault(match.group(1), match.group(2))
        self._ref, self._ref_key = None, None

    def close(self) -> None:
        super().close()
        self._finish_reference()


def _parse_value(text: str) -> tuple[float | None, float | None]:
    match = _VALUE.match(text)
    if not match:
        return None, None
    return float(match.group(1)), (float(match.group(2)) if match.group(2) else None)


def _split_units(header: str) -> tuple[str, str | None]:
    """'ΔvapH (kJ/mol)' -> ('ΔvapH', 'kJ/mol'); 'Gas basicity (review) (kJ/mol)' -> ('Gas basicity (review)', 'kJ/mol')."""
    match = re.match(r"^(.*\S)\s*\(([^()]+)\)$", header)
    return (match.group(1), match.group(2)) if match else (header, None)


def parse_page(html: str) -> _Page:
    page = _Page()
    page.feed(html)
    page.close()
    return page


def parse_compound(page: _Page, *, source_id: str | None = None) -> Compound:
    fields = page.fields
    weight = fields.get("Molecular weight")
    try:
        mw = float(weight) if weight else None
    except ValueError:
        mw = None
    return Compound(
        name=page.h1 or page.title,
        formula=fields.get("Formula"),
        molecular_weight=mw,
        cas=fields.get("CAS Registry Number"),
        inchi=fields.get("IUPAC Standard InChI"),
        inchikey=fields.get("IUPAC Standard InChIKey"),
        source_id=source_id,
    )


def parse_values(page: _Page) -> list[ReferenceValue]:
    """All data rows of all tables except the vibrational table."""
    out: list[ReferenceValue] = []
    for table in page.tables:
        if table["label"] in ("Vibrational data", "List of Notes", "") or table["section"] in ("References", "Notes"):
            continue
        header: list[str] = []
        for cells, is_header in table["rows"]:
            if is_header:
                header = cells
                continue
            if not header or len(cells) != len(header):
                continue
            row = dict(zip(header, cells))
            meta = {k.lower(): v for k, v in row.items() if k.lower() in _META_COLUMNS}
            reference = meta.get("reference") or None
            if reference in ("N/A", ""):
                reference = None
            if header[:3] == ["Quantity", "Value", "Units"]:
                quantity, value_text, units = cells[0], cells[1], cells[2] or None
                conditions: dict[str, str] = {}
            else:
                data_columns = [h for h in header if h.lower() not in _META_COLUMNS]
                # The quantity is the first column that is not the temperature axis of a fit.
                if table["label"] == "Antoine Equation Parameters" or (data_columns[0].startswith("Temperature") and len(data_columns) > 1):
                    # Parameters of a fit over a temperature range: keep the whole row, parse nothing.
                    quantity, units, value_text = table["label"], None, "; ".join(f"{h} = {row[h]}" for h in data_columns)
                    conditions = {h: row[h] for h in data_columns}
                else:
                    # The quantity is the first column printed with units ("AE (eV)"), else the first column.
                    lead = next((h for h in data_columns if _split_units(h)[1]), data_columns[0])
                    quantity, units = _split_units(lead)
                    value_text = row[lead]
                    conditions = {h: row[h] for h in data_columns if h != lead and row[h]}
            value, uncertainty = _parse_value(value_text)
            out.append(
                ReferenceValue(
                    quantity=quantity,
                    value_text=value_text,
                    value=value,
                    uncertainty=uncertainty,
                    units=units,
                    section=table["section"],
                    table=table["label"],
                    method=(meta.get("method") or None) if meta.get("method") != "N/A" else None,
                    reference=reference,
                    citation=page.references.get(reference) if reference else None,
                    comment=meta.get("comment") or meta.get("comments") or None,
                    conditions=conditions,
                )
            )
    return out


def parse_vibrations(page: _Page) -> list[VibrationalMode]:
    """Rows of the 'Vibrational data' table: symmetry, number, mode, selected value, IR and Raman."""
    modes: list[VibrationalMode] = []
    reference = next(iter(page.references), None) if len(page.references) == 1 else None
    for table in page.tables:
        if table["label"] != "Vibrational data":
            continue
        for cells, is_header in table["rows"]:
            if is_header or len(cells) != 10:
                continue
            sym, number, mode, value, rating, ir, ir_phase, raman, raman_phase, comment = cells
            try:
                wavenumber: float | None = float(value)
            except ValueError:
                wavenumber = None
            modes.append(
                VibrationalMode(
                    symmetry=sym,
                    number=int(number) if number.isdigit() else None,
                    description=mode,
                    selected_wavenumber=wavenumber,
                    rating=rating or None,
                    infrared=f"{ir} ({ir_phase})" if ir else None,
                    raman=f"{raman} ({raman_phase})" if raman else None,
                    comment=comment or None,
                    reference=reference,
                    citation=page.references.get(reference) if reference else None,
                )
            )
    return modes


def build_url(query: str, sections: list[str] | None = None) -> str:
    """Search URL for a name or a CAS registry number, with the requested data sections."""
    names = list(SECTIONS) if not sections else sections
    unknown = [s for s in names if s not in SECTIONS]
    if unknown:
        raise ValueError(f"unknown section(s) {unknown}; expected {sorted(SECTIONS)}")
    mask = 0
    for name in names:
        mask |= SECTIONS[name]
    key = "ID" if _CAS.match(query.strip()) or re.match(r"^[CBR]\d+$", query.strip()) else "Name"
    return f"{BASE}?{key}={quote_plus(query.strip())}&Units=SI&Mask={mask:X}"


def parse_record(html: str, *, query: str, url: str, retrieved: str) -> ReferenceRecord:
    """Turn one WebBook page into a record, or raise a structured lookup error."""
    page = parse_page(html)
    title = page.title
    if "Not Found" in title or "Not Found" in page.h1:
        raise CompoundNotFound(f"NIST WebBook has no entry for {query!r}", query=query, source="nist-webbook", url=url)
    if title.startswith("Search Results") or (page.candidates and "CAS Registry Number" not in page.fields):
        candidates = [
            {"name": c["name"], "formula": c["formula"], "id": (re.search(r"ID=([A-Z]\d+)", c["href"]) or [None, None])[1], "url": urljoin(BASE, c["href"])}
            for c in page.candidates
        ]
        raise AmbiguousCompound(
            f"{len(candidates)} WebBook entries match {query!r}; repeat the query with a CAS number or an id",
            query=query, source="nist-webbook", url=url, candidates=candidates[:50], n_candidates=len(candidates),
        )
    source_id = None
    if page.fields.get("CAS Registry Number"):
        source_id = "C" + page.fields["CAS Registry Number"].replace("-", "")
    values = parse_values(page)
    vibrations = parse_vibrations(page)
    notes = []
    if not values and not vibrations:
        notes.append("The WebBook entry exists but has no data in the requested sections.")
    return ReferenceRecord(
        query=query,
        source="nist-webbook",
        source_title=SOURCE_TITLE,
        url=url,
        retrieved=retrieved,
        compound=parse_compound(page, source_id=source_id),
        values=tuple(values),
        vibrations=tuple(vibrations),
        notes=tuple(notes),
        licence_note=LICENCE_NOTE,
    )


def lookup(query: str, *, sections: list[str] | None = None, fetch=None) -> ReferenceRecord:
    """Fetch and parse the WebBook entry for a compound name, CAS number or WebBook id.

    The vibrational table is requested on its own page, so that the single citation of that
    page (the compilation the table comes from) can be attached to every mode.
    """
    if fetch is None:
        from karml.reference.http import make_fetcher

        fetch = make_fetcher()
    names = list(SECTIONS) if not sections else list(sections)
    build_url(query, names)   # validates the section names before any request
    record: ReferenceRecord | None = None
    others = [n for n in names if n != "vibrations"]
    if others:
        url = build_url(query, others)
        fetched = fetch(url)
        record = parse_record(fetched.text, query=query, url=url, retrieved=fetched.retrieved)
    if "vibrations" in names:
        # Use the resolved id for the second request: a name can be ambiguous, an id cannot.
        key = record.compound.source_id if record and record.compound.source_id else query
        url = build_url(key, ["vibrations"])
        fetched = fetch(url)
        vib = parse_record(fetched.text, query=query, url=url, retrieved=fetched.retrieved)
        if record is None:
            record = vib
        else:
            from dataclasses import replace

            record = replace(record, vibrations=vib.vibrations, values=record.values + vib.values,
                             notes=record.notes + (f"Vibrational data from {url}",))
    assert record is not None
    return record
