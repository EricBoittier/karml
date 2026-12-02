"""Rotation invariance (E) / equivariance (F) of trained checkpoints: 100 random SO(3) rotations of test structures.
  python invariance_check.py <ckpt.json> <mol> [n_struct=32] [n_rot=100]  -> prints and appends to l0/invariance.jsonl
Float32 (default JAX), CPU or GPU. Rotation about the origin (models are translation-invariant)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import DATA, HERE, KCAL, MOL, load_model, predict  # noqa
import jax
from karml.utils.rotations import sample_random_rotations

ck, mol = sys.argv[1], sys.argv[2]
ns = int(sys.argv[3]) if len(sys.argv) > 3 else 32; nr = int(sys.argv[4]) if len(sys.argv) > 4 else 100
d = np.load(DATA / f"{mol}_test.npz", allow_pickle=True)
idx = np.random.default_rng(0).choice(len(d["N"]), ns, replace=False)
R, Z, N = d["R"][idx].astype(np.float32), d["Z"][idx], d["N"][idx]
_, params, model = load_model(ck, MOL[mol]["pad"])
E0, F0 = predict(model, params, R, Z, N)
rots = np.asarray(sample_random_rotations(jax.random.PRNGKey(7), num=nr))
Rr = np.einsum("kij,saj->ksai", rots, R).reshape(nr * ns, *R.shape[1:])
Er, Fr = predict(model, params, Rr, np.tile(Z, (nr, 1)), np.tile(N, nr), batch_size=256)
Er = Er.reshape(nr, ns); Fr = Fr.reshape(nr, ns, *F0.shape[1:])
Fback = np.einsum("kji,ksaj->ksai", rots, Fr)          # R^T F_rot
dE = np.abs(Er - E0[None]) * KCAL; dF = np.abs(Fback - F0[None]) * KCAL
res = dict(ckpt=Path(ck).name, mol=mol, n_struct=ns, n_rot=nr, E_absmax_kcal=float(dE.max()), E_mean_kcal=float(dE.mean()),
           F_absmax_kcal_A=float(dF.max()), F_mean_kcal_A=float(dF.mean()),
           E_relmax=float((np.abs(Er - E0[None]) / np.maximum(np.abs(E0[None]), 1e-8)).max()),
           F_typical_kcal_A=float(np.abs(F0).mean() * KCAL))
print(json.dumps(res)); (HERE / "l0").mkdir(parents=True, exist_ok=True); open(HERE / "l0" / "invariance.jsonl", "a").write(json.dumps(res) + "\n")
