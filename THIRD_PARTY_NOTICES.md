# Third-party software and data shipped in this repository

karml itself is MIT-licensed (see `LICENSE`). The repository also contains third-party material under its own terms.
This file records what is there; entries marked TODO need the maintainer's confirmation before a release.

| component | location | licence | note |
|---|---|---|---|
| CHARMM (c52a1 source tree, with MLpot/ML-MM C API patches) | `setup/charmm.tar.xz` (extracted to `setup/charmm/`), fixes in `setup/charmm_tarball_fixes.patch`, overlays in `setup/nbonds/`, `setup/image/` | CHARMM licence agreement, see the CHARMM project (<https://www.charmm.org/>) | the tarball carries no top-level CHARMM licence file and the Fortran sources have no licence header; see the statement below |
| pyCHARMM (Python bindings, `setup/charmm/tool/pycharmm`) | inside the CHARMM tarball | **GPL-3.0-or-later** (GNU General Public License v3 or later; file headers and `tool/pycharmm/LICENSE`, copyright J. Buckner) | source: `setup/charmm/tool/pycharmm/` after extracting `setup/charmm.tar.xz`; licence text: `setup/charmm/tool/pycharmm/LICENSE` and <https://www.gnu.org/licenses/gpl-3.0.html>. Kept in the repository tree under its own licence; **not packaged** into the karml wheel/sdist (`pyproject.toml` packages `karml*` only since #6). karml's own code is MIT; the GPL applies to pyCHARMM and to any distribution that bundles it |
| Packmol | `karml/generate/packmol/` | MIT (`karml/generate/packmol/LICENSE`) | |
| pyVPT2 (VPT2 algebra: x_ij, G0, Fermi-resonance detection/deperturbation, GVPT2 polyad solver) | `karml/vpt2/algebra.py` (vectorised translation of `pyvpt2/vpt2.py` and `pyvpt2/fermi_solver.py`, commit ab6b5b8d) | BSD-3-Clause, Copyright 2021-2024 Philip Nelson; <https://github.com/philipmnel/pyvpt2> | licence text below and in `karml/vpt2/LICENSE-pyvpt2` (shipped in the wheel); no pyvpt2 code is imported at run time |
| CHARMM force-field files (CGenFF, topology/parameter files) | `karml/data/charmm/`, `setup/charmm/toppar` | CGenFF/CHARMM force-field terms of the MacKerell lab; [maintainer to confirm] | |
| CHARMM source overlays (nonbonded and image routines, incl. DCM/GRaPe modules) | `setup/nbonds/`, `setup/image/` | part of CHARMM, see the CHARMM statement below | |

## CHARMM redistribution statement

[maintainer to confirm] Whether and on what terms the CHARMM sources in `setup/` may be redistributed. The exact licence text or URL, the permitted-redistribution wording and the date of the agreement
have not been verified from this repository; replace this line by the confirmed statement before the release is tagged.

## Wheel and sdist

The published wheel and sdist contain the `karml` package only. It is MIT-licensed except `karml/vpt2/algebra.py`, which is
derived from pyVPT2 under BSD-3-Clause; that licence ships with it as `karml/vpt2/LICENSE-pyvpt2`. `setup/charmm.tar.xz`, `setup/charmm_tarball_fixes.patch`
and the pyCHARMM sources are part of the git repository (and its GitHub/Zenodo source archive) but not of the PyPI artefacts.

## pyVPT2 licence (BSD-3-Clause)

`karml/vpt2/algebra.py` contains a translation of parts of pyVPT2:

```
Copyright 2021-2024 Philip Nelson

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
