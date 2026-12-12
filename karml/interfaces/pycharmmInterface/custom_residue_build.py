"""Build a residue made by ``karml make-res --smiles`` in CHARMM and minimise it.

The residue's topology and its copied parameters are appended to CGenFF the same way
``KARML_CGENFF_EXTRA_RTF`` / ``KARML_CGENFF_EXTRA_PRM`` files are; the coordinates are the
embedded geometry of the residue, so no internal-coordinate table is needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _skip_energy_show(asked: bool) -> bool:
    """As ``make-res --res``: CHARMM's energy table can segfault under Slurm, so it is skipped there."""
    import os

    env = os.environ
    return (
        asked
        or env.get("SKIP_CHARMM_ENERGY_SHOW", "").lower() in ("1", "yes", "true")
        or (bool(env.get("SLURM_JOB_ID")) and env.get("RUN_CHARMM_ENERGY_SHOW") != "1")
    )


def build_in_charmm(
    residue: Any,
    out_dir: str | Path,
    rtf_path: str | Path,
    prm_path: str | Path,
    *,
    skip_energy_show: bool = False,
) -> dict[str, Any]:
    """Generate ``residue`` in CHARMM, minimise it, write ``<name>.psf`` and ``<name>_min.pdb`` to ``out_dir``.

    Returns ``{"n_atoms", "e_start", "e_min", "psf", "pdb"}`` (energies in kcal/mol; ``e_start`` is
    ``None`` when the energy table is skipped).
    """
    import pandas as pd

    from karml.interfaces.pycharmmInterface import import_pycharmm  # noqa: F401  (sets up libcharmm)
    import pycharmm
    import pycharmm.coor as coor
    import pycharmm.energy as energy
    import pycharmm.generate as gen
    import pycharmm.minimize as minimize
    import pycharmm.read as read
    import pycharmm.write as write

    from karml.interfaces.pycharmmInterface.cgenff_residues import extra_cgenff_prm_paths, extra_cgenff_rtf_paths
    from karml.interfaces.pycharmmInterface.charmm_levels import charmm_relaxed_bomlev
    from karml.interfaces.pycharmmInterface.nbonds_config import (
        CGENFF_PRM_BOMLEV,
        _rtf_path_for_append,
        read_cgenff_prm,
        read_cgenff_toppar,
    )

    out = Path(out_dir)
    name = residue.name
    pycharmm.lingo.charmm_script("DELETE ATOM SELE ALL END")
    read_cgenff_toppar()
    # read_cgenff_toppar has already appended the files when the environment names them
    # (a second make-res --smiles --build after the export lines were set).
    if Path(rtf_path).resolve() not in extra_cgenff_rtf_paths():
        with charmm_relaxed_bomlev(CGENFF_PRM_BOMLEV):
            read.rtf(_rtf_path_for_append(rtf_path), append=True)
    has_parameters = any(residue.parameter_lines.get(section) for section in residue.parameter_lines)
    if has_parameters and Path(prm_path).resolve() not in extra_cgenff_prm_paths():
        read_cgenff_prm(prm_path=prm_path, append=True, bomlev=False)
    read.sequence_string(name)
    gen.new_segment(seg_name=name, setup_ic=False)
    if coor.get_natom() != len(residue.coordinates):
        raise RuntimeError(
            f"CHARMM built {coor.get_natom()} atoms for {name}, the residue has {len(residue.coordinates)}"
        )
    coor.set_positions(pd.DataFrame(list(residue.coordinates), columns=["x", "y", "z"]))
    skip = _skip_energy_show(skip_energy_show)
    e_start = None
    if not skip:
        energy.show()
        e_start = float(energy.get_total())
    minimize.run_sd(nstep=200, tolenr=1e-4)
    minimize.run_abnr(nstep=2000, tolgrd=1e-3)
    if not skip:
        energy.show()
    e_min = float(energy.get_total())  # the minimiser's last energy when the table is skipped
    psf = out / f"{name.lower()}.psf"
    pdb = out / f"{name.lower()}_min.pdb"
    write.psf_card(str(psf))
    write.coor_pdb(str(pdb))
    return {"n_atoms": int(coor.get_natom()), "e_start": e_start, "e_min": e_min, "psf": psf, "pdb": pdb}
