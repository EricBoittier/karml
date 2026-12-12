"""Write sampled geometries for labelling: training-contract npz and ORCA inputs.

The npz follows the karml training contract (``R`` Angstrom, padded; ``Z`` padded with 0; ``N``;
``E``/``F`` present but NaN until labelled) plus free-form provenance arrays (``scan_id``,
``scan_coord``, ``score`` ...), so a labelled file can go straight into ``fix-and-split`` /
``physnet-train`` once ``E``/``F`` are filled in.

ORCA inputs default to an RI-MP2/def2-TZVP EnGrad level (the one used in
``examples/mp2_acodcm``); pass ``keywords`` for any other level.
Collecting: ``E_total[eV] = E_h * 27.211386``; ``F[eV/A] = -grad[E_h/bohr] * 27.211386 / 0.529177``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_ORCA_KEYWORDS = "! RI-MP2 def2-TZVP def2-TZVP/C def2/J RIJCOSX TightSCF EnGrad"

_ORCA_TEMPLATE = """{kw}

%pal
  nprocs {nprocs}
end

%maxcore {maxcore}

%scf
  MaxIter 300
  ConvForced true
end
{gpu}
* xyz {charge} {mult}
{xyz}
*
"""


def _symbol(z: int) -> str:
    from ase.data import chemical_symbols

    return chemical_symbols[int(z)]


def render_orca_input(R, Z, *, keywords: str = DEFAULT_ORCA_KEYWORDS, nprocs: int = 4, maxcore: int = 3000,
                      charge: int = 0, mult: int = 1, gpu: bool = False) -> str:
    """One ORCA input (xyz block in Angstrom) for an unpadded geometry.

    ``gpu=True`` adds ``%method UseGPU true end`` (ORCA 7). The keywords must then name an RI-JK
    level with a JK fitting basis; otherwise :class:`OrcaGpuSettingsError` is raised and nothing
    is written. RI-JK and RIJCOSX are different levels: do not mix their labels in one data set.
    """
    gpu_block = ""
    if gpu:
        from karml.interfaces.qc_backends.orca_program import orca_gpu_block

        gpu_block = "\n" + orca_gpu_block(keywords) + "\n"
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=int)
    xyz = "\n".join(f"  {_symbol(z):2s} {x:14.8f} {y:14.8f} {w:14.8f}" for z, (x, y, w) in zip(Z, R) if z > 0)
    return _ORCA_TEMPLATE.format(kw=keywords, nprocs=nprocs, maxcore=maxcore, charge=charge, mult=mult, xyz=xyz,
                                 gpu=gpu_block)


def write_orca_inputs(out_dir: str | Path, R, Z, N, *, stem: str = "geom", keywords: str = DEFAULT_ORCA_KEYWORDS,
                      nprocs: int = 4, maxcore: int = 3000, rows: Iterable[int] | None = None,
                      gpu: bool = False) -> list[Path]:
    """Write ``<stem>_<row>.inp`` for each row of padded arrays ``R`` (B, pad, 3), ``Z`` (B, pad), ``N``."""
    if gpu:   # check the level before creating anything
        from karml.interfaces.qc_backends.orca_program import orca_gpu_block

        orca_gpu_block(keywords)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    R, Z, N = np.asarray(R), np.asarray(Z), np.asarray(N)
    paths = []
    for i in (range(len(N)) if rows is None else rows):
        n = int(N[i])
        p = out / f"{stem}_{i:06d}.inp"
        p.write_text(render_orca_input(R[i, :n], Z[i, :n], keywords=keywords, nprocs=nprocs, maxcore=maxcore, gpu=gpu))
        paths.append(p)
    return paths


def pad_geometries(R_list, Z_list, pad: int | None = None):
    """Stack ragged geometries into padded ``R`` (B, pad, 3), ``Z`` (B, pad), ``N`` (B,)."""
    n_max = max(len(z) for z in Z_list) if Z_list else 0
    pad = int(pad or n_max)
    if n_max > pad:
        raise ValueError(f"pad={pad} smaller than the largest structure ({n_max} atoms)")
    B = len(Z_list)
    R = np.zeros((B, pad, 3))
    Z = np.zeros((B, pad), dtype=np.int32)
    N = np.zeros(B, dtype=np.int32)
    for i, (r, z) in enumerate(zip(R_list, Z_list)):
        n = len(z)
        R[i, :n] = r
        Z[i, :n] = z
        N[i] = n
    return R, Z, N


def write_label_npz(path: str | Path, R_list, Z_list, *, pad: int | None = None, **extra) -> Path:
    """Write unlabelled geometries in the training-npz contract (E/F NaN) plus provenance arrays."""
    R, Z, N = pad_geometries(R_list, Z_list, pad)
    out = {
        "R": R,
        "Z": Z,
        "N": N,
        "E": np.full(len(N), np.nan),
        "F": np.full(R.shape, np.nan),
    }
    for k, v in extra.items():
        out[k] = np.asarray(v)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path


def inverse_distance_descriptor(R: np.ndarray, Z=None) -> np.ndarray:
    """Rotation/translation invariant descriptor: all inverse interatomic distances (B, n(n-1)/2).

    With ``Z`` the values are sorted within each element-pair group, which makes the descriptor
    invariant to permuted labels of same-element atoms (e.g. methyl H swapped between frames).
    """
    R = np.asarray(R, dtype=float)
    if R.ndim == 2:
        R = R[None]
    n = R.shape[1]
    iu = np.triu_indices(n, 1)
    d = np.linalg.norm(R[:, :, None, :] - R[:, None, :, :], axis=-1)[:, iu[0], iu[1]]
    x = 1.0 / np.maximum(d, 1e-6)
    if Z is None:
        return x
    Z = np.asarray(Z).reshape(-1)
    keys = np.array([min(Z[i], Z[j]) * 1000 + max(Z[i], Z[j]) for i, j in zip(*iu)])
    order = np.argsort(keys, kind="stable")
    x, keys = x[:, order], keys[order]
    out = np.empty_like(x)
    for k in np.unique(keys):
        m = keys == k
        out[:, m] = np.sort(x[:, m], axis=1)
    return out
