---
name: karml-reference-data
description: Get experimental and database reference values with their citations (NIST Chemistry WebBook, PubChem) to compare with karml simulation results. Use when a computed density, enthalpy of vaporization, boiling point, heat capacity, vibrational frequency, ionization energy or similar quantity needs an experimental value, or when the user asks for NIST or literature data for a molecule.
---

# Reference values for comparison

Never quote an experimental number from memory. Look it up, and report it with its source.

```bash
karml reference acetone --section phase --quantity 'vapH|Tboil'
karml reference 75-09-2 --section vibrations                      # dichloromethane, by CAS number
karml reference acetone --source pubchem --quantity 'density|viscosity'
karml reference acetone --json --out acetone_reference.json       # all sections, saved with provenance
```

```python
from karml.reference import lookup, filter_values
record = lookup("67-64-1", source="nist-webbook", sections=["phase"])
for v in filter_values(record.values, "vapH"):
    print(v.quantity, v.value, v.uncertainty, v.units, v.conditions, v.method, v.reference)
```

## Sources

| `--source` | Holds | Form |
|---|---|---|
| `nist-webbook` (default) | gas and condensed-phase thermochemistry (ΔfH°, S°, Cp), phase change (Tboil, Tfus, Tc, ΔvapH, ΔfusH, Antoine parameters), ion energetics (IE, EA, proton affinity), tables of vibrational fundamentals | numbers with units, method, citation |
| `pubchem` | identifiers; density, viscosity, refractive index, surface tension, vapour pressure and more | verbatim text from depositors, not parsed |

WebBook sections (`--section`, repeatable): `gas`, `condensed`, `phase`, `ion`, `vibrations`.

The WebBook has no liquid densities. PubChem has them as text such as "0.7845 g/cu cm at 20 °C": read the unit and
the temperature from the text. For a critical comparison, go to the primary source that the row cites.

## Rules

- **Use a CAS number** when the name could match several compounds. An ambiguous name returns the candidates and a
  nonzero exit code; pick with the user, do not take the first.
- **The command returns every row; choosing is your job, and you must say how you chose.** One quantity often has
  several rows (enthalpy of vaporization of acetone: more than twenty). Match the conditions of the simulation:
  temperature, pressure, phase. `ΔvapH` rows carry their own temperature; for `ΔvapH°` (standard conditions) and
  for averaged rows, check the method and comment columns and the WebBook page before relying on the temperature.
- **Units.** WebBook energies are in kJ/mol, temperatures in K, wavenumbers in cm⁻¹. karml reports many energies in
  kcal/mol or eV: convert explicitly (1 kcal/mol = 4.184 kJ/mol) and show both.
- **Like with like.** Experimental fundamentals are anharmonic: compare them with VPT2 fundamentals, not with
  harmonic frequencies. An enthalpy of vaporization from simulation needs the same definition (including the
  RT term) as the experimental one.
- **Cite.** Give the primary reference printed with the value (`reference`, full form in `citation` in the JSON),
  the database, the URL and the retrieval date. Example: "ΔvapH° = 31.27 kJ/mol (Majer and Svoboda, 1985; NIST
  Chemistry WebBook, SRD 69, retrieved 2026-12-12)".
- **Failures.** `not_found`, `ambiguous` and `unavailable` are reported with a nonzero exit code. Report them as
  such. A missing value stays missing.
- Responses are cached for 30 days in `~/.cache/karml/reference`; `--no-cache` forces a new request.
