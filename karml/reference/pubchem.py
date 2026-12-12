"""PubChem: compound identifiers (PUG REST) and experimental properties (PUG View).

The experimental properties are free text contributed by many depositors, with mixed units
and conditions. They are returned verbatim with their source; nothing is parsed into numbers.
"""

from __future__ import annotations

import json
from urllib.parse import quote

from karml.reference.records import Compound, CompoundNotFound, ReferenceRecord, ReferenceValue, SourceUnavailable

REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
VIEW = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
SOURCE_TITLE = "PubChem (National Library of Medicine)"
_PROPERTIES = "Title,MolecularFormula,MolecularWeight,InChI,InChIKey,IUPACName"


def identifiers_url(query: str) -> str:
    return f"{REST}/compound/name/{quote(query.strip(), safe='')}/property/{_PROPERTIES}/JSON"


def properties_url(cid: int | str) -> str:
    return f"{VIEW}/data/compound/{cid}/JSON?heading=Experimental+Properties"


def parse_identifiers(text: str, *, query: str, url: str) -> Compound:
    data = json.loads(text)
    rows = data.get("PropertyTable", {}).get("Properties") or []
    if not rows:
        raise CompoundNotFound(f"PubChem has no compound named {query!r}", query=query, source="pubchem", url=url)
    row = rows[0]
    weight = row.get("MolecularWeight")
    return Compound(
        name=row.get("Title") or row.get("IUPACName") or query,
        formula=row.get("MolecularFormula"),
        molecular_weight=float(weight) if weight not in (None, "") else None,
        inchi=row.get("InChI"),
        inchikey=row.get("InChIKey"),
        source_id=str(row["CID"]),
    )


def parse_properties(text: str) -> list[ReferenceValue]:
    """Every string under 'Experimental Properties', verbatim, with depositor and citation."""
    record = json.loads(text).get("Record", {})
    sources = {ref.get("ReferenceNumber"): ref for ref in record.get("Reference", [])}
    out: list[ReferenceValue] = []

    def walk(sections: list[dict]) -> None:
        for section in sections:
            heading = section.get("TOCHeading", "")
            for info in section.get("Information", []):
                source = sources.get(info.get("ReferenceNumber"), {})
                citations = info.get("Reference") or []
                value = info.get("Value", {})
                texts = [s.get("String", "") for s in value.get("StringWithMarkup", [])]
                if not texts and "Number" in value:
                    texts = [", ".join(str(n) for n in value["Number"]) + (f" {value['Unit']}" if value.get("Unit") else "")]
                for text_value in texts:
                    if not text_value:
                        continue
                    out.append(
                        ReferenceValue(
                            quantity=heading if not info.get("Name") or info.get("Name") == heading else f"{heading}: {info['Name']}",
                            value_text=text_value,
                            value=None,
                            uncertainty=None,
                            units=None,
                            section="Experimental Properties",
                            table=heading,
                            reference=source.get("SourceName"),
                            citation="; ".join(citations) or source.get("URL"),
                            comment=info.get("Description"),
                        )
                    )
            walk(section.get("Section", []))

    walk(record.get("Section", []))
    return out


def lookup(query: str, *, properties: bool = True, fetch=None) -> ReferenceRecord:
    """Identifiers for a name or CAS number and, optionally, the experimental-property strings."""
    if fetch is None:
        from karml.reference.http import make_fetcher

        fetch = make_fetcher()
    url = identifiers_url(query)
    try:
        fetched = fetch(url)
    except SourceUnavailable as exc:
        if exc.payload.get("http_status") == 404:
            raise CompoundNotFound(f"PubChem has no compound named {query!r}", query=query, source="pubchem", url=url) from exc
        raise
    compound = parse_identifiers(fetched.text, query=query, url=url)
    values: list[ReferenceValue] = []
    notes = ["Property strings are verbatim text from PubChem depositors; units and conditions are inside the text."]
    page_url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{compound.source_id}"
    if properties:
        try:
            values = parse_properties(fetch(properties_url(compound.source_id)).text)
        except SourceUnavailable as exc:
            if exc.payload.get("http_status") != 404:
                raise
            notes.append("PubChem lists no experimental properties for this compound.")
    return ReferenceRecord(
        query=query,
        source="pubchem",
        source_title=SOURCE_TITLE,
        url=page_url,
        retrieved=fetched.retrieved,
        compound=compound,
        values=tuple(values),
        notes=tuple(notes),
        licence_note="Each value belongs to the depositor named with it; see the licence of that source on PubChem.",
    )
