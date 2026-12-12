"""Reference-data sources: parsing, provenance and structured failures. No network."""

from __future__ import annotations

import json

import pytest

from karml.cli import reference as cli
from karml.reference import AmbiguousCompound, CompoundNotFound, SourceUnavailable, filter_values, lookup
from karml.reference import nist_webbook
from karml.reference.http import Fetched

# Hand-written pages in the structure of the WebBook (made-up compound and numbers).
COMPOUND_HEAD = """<html><head><title>Examplone</title></head><body>
<h1><span>NIST</span> Chemistry WebBook<span>, SRD 69</span></h1>
<h1 id="Top">Examplone</h1>
<ul>
<li><strong><a href="x">Formula</a>:</strong> C<sub>3</sub>H<sub>6</sub>O</li>
<li><strong><a href="x">Molecular weight</a>:</strong> 58.0791</li>
<li><strong>IUPAC Standard InChIKey:</strong> <span>AAAAAAAAAAAAAA-UHFFFAOYSA-N</span><button>Copy</button></li>
<li><strong>CAS Registry Number:</strong> 112-23-3</li>
</ul>
"""
PHASE = COMPOUND_HEAD + """
<h2 id="Thermo-Phase">Phase change data</h2>
<table aria-label="One dimensional data">
<tr><th>Quantity</th><th>Value</th><th>Units</th><th>Method</th><th>Reference</th><th>Comment</th></tr>
<tr><td>T<sub>boil</sub></td><td>329.3 &plusmn; 0.3</td><td>K</td><td><a href="x">AVG</a></td><td>N/A</td><td>Average of 3 values</td></tr>
<tr><td>&Delta;<sub>vap</sub>H&deg;</td><td>31.27</td><td>kJ/mol</td><td>N/A</td><td><a href="#ref-1">Doe and Roe, 1985</a></td><td></td></tr>
<tr><td>P<sub>c</sub></td><td>&gt;47.</td><td>bar</td><td>N/A</td><td><a href="#ref-1">Doe and Roe, 1985</a></td><td></td></tr>
</table>
<table aria-label="Enthalpy of vaporization">
<tr><th>&Delta;<sub>vap</sub>H (kJ/mol)</th><th>Temperature (K)</th><th>Method</th><th>Reference</th><th>Comment</th></tr>
<tr><td>29.1</td><td>329.3</td><td>N/A</td><td><a href="#ref-1">Doe and Roe, 1985</a></td><td></td></tr>
</table>
<table aria-label="Antoine Equation Parameters">
<tr><th>Temperature (K)</th><th>A</th><th>B</th><th>C</th><th>Reference</th><th>Comment</th></tr>
<tr><td>259.16 to 507.60</td><td>4.42448</td><td>1312.253</td><td>-32.445</td><td>Poe, 1974</td><td>Coefficents calculated by NIST</td></tr>
</table>
<table aria-label="Appearance energy determinations">
<tr><th>Ion</th><th>AE (eV)</th><th>Other Products</th><th>Method</th><th>Reference</th><th>Comment</th></tr>
<tr><td>CH3+</td><td>13.2</td><td>C2H3O</td><td>EI</td><td>Poe, 1974</td><td></td></tr>
</table>
<h2 id="Refs">References</h2>
<p><span id="ref-1"><strong>Doe and Roe, 1985</strong></span><br />
<a href="x">Doe, J.</a>; <a href="x">Roe, R.</a>, <strong>A made-up compilation</strong>, Blackwell, Oxford, 1985, 300. [<a href="x">all data</a>]</p>
<p><span id="ref-2"><strong>Poe, 1974</strong></span><br /><a href="x">Poe, E.</a>, <em>J. Invented Data</em>, 1974, 6, 693. [<a href="x">all data</a>]</p>
<h2 id="Notes">Notes</h2>
</body></html>"""
VIBRATIONS = COMPOUND_HEAD + """
<h2 id="Electronic-Spec">Vibrational and/or electronic energy levels</h2>
<table summary="Vibrational data">
<tr><th>Sym.</th><th>No</th><th>Approximate</th><th colspan="2">Selected&nbsp;Freq.</th><th colspan="2">Infrared</th><th colspan="2">Raman</th><th>Comments</th></tr>
<tr><th>Species</th><th></th><th>type of mode</th><th>Value</th><th>Rating</th><th>Value</th><th>Phase</th><th>Value</th><th>Phase</th><th></th></tr>
<tr><td>a<sub>1</sub></td><td>3</td><td>CO str</td><td>1731</td><td>C</td><td>1731&nbsp;VS</td><td>gas</td><td>1710.5&nbsp;S&nbsp;p</td><td>liq.</td><td></td></tr>
<tr><td>b<sub>1</sub></td><td>12</td><td>Torsion</td><td>105</td><td>E</td><td></td><td></td><td></td><td></td><td>MW</td></tr>
</table>
<h2 id="Refs">References</h2>
<p><span id="ref-1"><strong>Tabler, 1972</strong></span><br /><a href="x">Tabler, T.</a>, <strong>Made-up tables of frequencies</strong>, 1972, 1-160. [<a href="x">all data</a>]</p>
<h2 id="Notes">Notes</h2></body></html>"""
NOT_FOUND = "<html><head><title>Name Not Found</title></head><body><h1 id='Top'>Name Not Found</h1></body></html>"
SEARCH = """<html><head><title>Search Results</title></head><body><h1 id="Top">Search Results</h1>
<ol><li><a href="/cgi/cbook.cgi?ID=C112233&amp;Units=SI">Examplone</a>  (C<sub>3</sub>H<sub>6</sub>O)</li>
<li><a href="/cgi/cbook.cgi?ID=C445566&amp;Units=SI">Examplone, 1-chloro-</a>  (C<sub>3</sub>H<sub>5</sub>ClO)</li></ol></body></html>"""


def fake_fetch(pages: dict[str, str]):
    calls: list[str] = []

    def fetch(url: str) -> Fetched:
        calls.append(url)
        for needle, text in pages.items():
            if needle in url:
                return Fetched(text, url, "2026-01-02T03:04:05Z", False)
        raise SourceUnavailable(f"HTTP 404 from {url}", url=url, http_status=404)

    fetch.calls = calls
    return fetch


def test_webbook_rows_keep_value_units_method_and_citation():
    record = nist_webbook.parse_record(PHASE, query="examplone", url="u", retrieved="t")
    c = record.compound
    assert (c.name, c.formula, c.cas, c.molecular_weight, c.source_id) == ("Examplone", "C3H6O", "112-23-3", 58.0791, "C112233")
    assert c.inchikey == "AAAAAAAAAAAAAA-UHFFFAOYSA-N"            # the copy button's text is not part of the value
    by_quantity = {v.quantity: v for v in record.values}
    tboil = by_quantity["Tboil"]
    assert (tboil.value, tboil.uncertainty, tboil.units, tboil.method, tboil.reference) == (329.3, 0.3, "K", "AVG", None)
    vap = by_quantity["ΔvapH°"]
    assert (vap.value, vap.uncertainty, vap.units, vap.section) == (31.27, None, "kJ/mol", "Phase change data")
    assert vap.reference == "Doe and Roe, 1985" and vap.citation.startswith("Doe, J.; Roe, R., A made-up compilation")
    assert by_quantity["Pc"].value is None and by_quantity["Pc"].value_text == ">47."   # a bound is not a number


def test_webbook_conditions_fits_and_non_leading_quantity_columns():
    values = nist_webbook.parse_record(PHASE, query="q", url="u", retrieved="t").values
    at_t = next(v for v in values if v.quantity == "ΔvapH")
    assert (at_t.value, at_t.units, at_t.conditions) == (29.1, "kJ/mol", {"Temperature (K)": "329.3"})
    antoine = next(v for v in values if v.table == "Antoine Equation Parameters")
    assert antoine.value is None and antoine.conditions == {"Temperature (K)": "259.16 to 507.60", "A": "4.42448", "B": "1312.253", "C": "-32.445"}
    ae = next(v for v in values if v.table == "Appearance energy determinations")
    assert (ae.quantity, ae.value, ae.units, ae.conditions) == ("AE", 13.2, "eV", {"Ion": "CH3+", "Other Products": "C2H3O"})
    assert [v.quantity for v in filter_values(values, "vaph")] == ["ΔvapH°", "ΔvapH"]


def test_webbook_vibrations_carry_the_page_citation():
    record = nist_webbook.parse_record(VIBRATIONS, query="q", url="u", retrieved="t")
    co, torsion = record.vibrations
    assert (co.symmetry, co.number, co.description, co.selected_wavenumber, co.rating) == ("a1", 3, "CO str", 1731.0, "C")
    assert (co.infrared, co.raman, co.reference) == ("1731 VS (gas)", "1710.5 S p (liq.)", "Tabler, 1972")
    assert (torsion.infrared, torsion.raman, torsion.comment) == (None, None, "MW")


def test_webbook_not_found_and_ambiguous_are_structured_failures():
    with pytest.raises(CompoundNotFound) as nf:
        nist_webbook.parse_record(NOT_FOUND, query="zzz", url="u", retrieved="t")
    assert nf.value.payload["status"] == "not_found"
    with pytest.raises(AmbiguousCompound) as amb:
        nist_webbook.parse_record(SEARCH, query="exam*", url="u", retrieved="t")
    assert [c["id"] for c in amb.value.payload["candidates"]] == ["C112233", "C445566"]
    assert amb.value.payload["candidates"][1]["formula"] == "C3H5ClO"


def test_webbook_urls_and_two_request_lookup():
    assert nist_webbook.build_url("acetone", ["phase"]).endswith("?Name=acetone&Units=SI&Mask=4")
    assert "ID=67-64-1" in nist_webbook.build_url("67-64-1") and nist_webbook.build_url("x").endswith("Mask=827")
    with pytest.raises(ValueError, match="unknown section"):
        nist_webbook.build_url("x", ["density"])
    fetch = fake_fetch({"Mask=800": VIBRATIONS, "Mask=4": PHASE})
    record = lookup("examplone", sections=["phase", "vibrations"], fetch=fetch)
    assert len(record.vibrations) == 2 and any(v.quantity == "Tboil" for v in record.values)
    assert "ID=C112233" in fetch.calls[1]          # the second request uses the resolved id, not the name
    assert record.retrieved == "2026-01-02T03:04:05Z" and record.source == "nist-webbook"


PUBCHEM_ID = json.dumps({"PropertyTable": {"Properties": [{"CID": 42, "Title": "Examplone", "MolecularFormula": "C3H6O", "MolecularWeight": "58.08", "InChIKey": "K"}]}})
PUBCHEM_VIEW = json.dumps({"Record": {
    "Reference": [{"ReferenceNumber": 7, "SourceName": "Some Data Bank", "URL": "https://example.org/42"}],
    "Section": [{"TOCHeading": "Experimental Properties", "Section": [
        {"TOCHeading": "Density", "Information": [
            {"ReferenceNumber": 7, "Reference": ["Doe J; Handbook, p. 3 (1999)"], "Value": {"StringWithMarkup": [{"String": "0.7845 g/cu cm at 20 °C"}]}}]},
        {"TOCHeading": "Kovats Retention Index", "Information": [{"ReferenceNumber": 7, "Name": "Standard non-polar", "Value": {"Number": [475.3, 481]}}]},
    ]}]}})


def test_pubchem_strings_stay_verbatim_with_their_source():
    record = lookup("examplone", source="pubchem", fetch=fake_fetch({"/property/": PUBCHEM_ID, "pug_view": PUBCHEM_VIEW}))
    assert record.compound.source_id == "42" and record.url.endswith("/compound/42")
    density = record.values[0]
    assert (density.quantity, density.value_text, density.value, density.units) == ("Density", "0.7845 g/cu cm at 20 °C", None, None)
    assert (density.reference, density.citation) == ("Some Data Bank", "Doe J; Handbook, p. 3 (1999)")
    assert record.values[1].quantity == "Kovats Retention Index: Standard non-polar" and record.values[1].value_text == "475.3, 481"
    with pytest.raises(CompoundNotFound):
        lookup("nope", source="pubchem", fetch=fake_fetch({}))
    with pytest.raises(ValueError, match="unknown source"):
        lookup("x", source="wikipedia")


def test_cli_json_report_and_nonzero_exit_on_partial_failure(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("karml.reference.http.make_fetcher", lambda **kw: fake_fetch({"Mask=4": PHASE}))
    out_file = tmp_path / "ref.json"
    argv = ["examplone", "--section", "phase", "--quantity", "vapH", "--json", "--out", str(out_file)]
    assert cli.main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == json.loads(out_file.read_text(encoding="utf-8"))
    result = payload["results"][0]
    assert result["status"] == "ok" and result["url"].startswith("https://webbook.nist.gov/")
    assert [v["quantity"] for v in result["values"]] == ["ΔvapH°", "ΔvapH"]
    # one source answers, the other fails: the run is incomplete and says so
    assert cli.main([*argv, "--source", "nist-webbook", "--source", "pubchem"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in payload["results"]] == ["ok", "not_found"] and payload["n_failed"] == 1


def test_cache_round_trip_keeps_the_original_retrieval_time(tmp_path, monkeypatch):
    from karml.reference import http

    monkeypatch.setenv("KARML_REFERENCE_CACHE", str(tmp_path))
    served: list[str] = []

    class Response:
        headers = type("H", (), {"get_content_charset": staticmethod(lambda: "utf-8")})()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"<html>x</html>"

        def geturl(self):
            return "https://example.org/final"

    def urlopen(request, timeout):
        served.append(request.get_header("User-agent"))
        return Response()

    monkeypatch.setattr(http.urllib.request, "urlopen", urlopen)
    first = http.make_fetcher()("https://example.org/a")
    second = http.make_fetcher()("https://example.org/a")
    assert served == ["karml-reference"]                     # one request, under a generic client name
    assert (first.from_cache, second.from_cache) == (False, True) and second.retrieved == first.retrieved
    assert http.make_fetcher(use_cache=False)("https://example.org/a").from_cache is False
