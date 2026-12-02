"""Rotated validation (``valid_rot_augment: K``) for physnet-train and rotated evaluation (``--rot K``) in the
mp2_acodcm example scripts.

Covers: the fixed-seed rotations are deterministic, proper and independent of the number of structures;
``valid_rot_augment: 0`` (and the key left out) reproduces the old validation exactly; with K > 0 the unrotated
values are unchanged, the history gets the ``*_rot`` / ``*_rot_max`` keys and the best model is selected on the
rotated mean; for a random-init e3x PhysNet (learning rate 0) the rotated energy MAE and loss equal the unrotated
ones to float32 tolerance; the eval-script rotation path on a toy npz with an exactly equivariant model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("e3x")

from karml.utils.rotations import fixed_rotations, rotate_structure_data  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[2] / "examples" / "mp2_acodcm" / "scripts"


# --------------------------------------------------------------------------------------------- rotations
def test_fixed_rotations_deterministic_and_proper():
    a = fixed_rotations(32, copy=0)
    b = fixed_rotations(32, copy=0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a @ a.transpose(0, 2, 1), np.broadcast_to(np.eye(3), a.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(a), 1.0, atol=1e-5)
    # row i depends only on (seed, copy, i): a prefix of a longer draw is the same
    np.testing.assert_array_equal(fixed_rotations(10, copy=0), a[:10])
    # different copies / seeds / rows give different matrices
    assert np.abs(fixed_rotations(32, copy=1) - a).max() > 0.1
    assert np.abs(fixed_rotations(32, copy=0, seed=7) - a).max() > 0.1
    assert np.abs(a[0] - a[1]).max() > 0.1


def test_rotate_structure_data():
    rng = np.random.default_rng(0)
    n = 5
    d = {"R": rng.normal(size=(n, 4, 3)), "F": rng.normal(size=(n, 4, 3)), "D": rng.normal(size=(n, 3)),
         "Q": rng.normal(size=(n, 9)), "E": rng.normal(size=(n, 1)), "Z": np.ones((n, 4), int)}
    d["R"][:, 3] = 0.0
    rot = fixed_rotations(n, 0)
    o = rotate_structure_data(d, rot)
    np.testing.assert_allclose(o["R"], np.einsum("bij,baj->bai", rot, d["R"]), atol=1e-12)
    np.testing.assert_allclose(o["F"], np.einsum("bij,baj->bai", rot, d["F"]), atol=1e-12)
    np.testing.assert_allclose(o["D"], np.einsum("bij,bj->bi", rot, d["D"]), atol=1e-12)
    q = d["Q"].reshape(n, 3, 3)
    np.testing.assert_allclose(o["Q"].reshape(n, 3, 3), rot @ q @ rot.transpose(0, 2, 1), atol=1e-12)
    assert o["E"] is d["E"] and o["Z"] is d["Z"]
    np.testing.assert_array_equal(o["R"][:, 3], 0.0)  # padding stays at zero
    # input untouched
    assert not np.allclose(o["R"], d["R"])
    with pytest.raises(ValueError):
        rotate_structure_data({"D": np.zeros((n, 4))}, rot)


def test_plateau_transform_smoke_with_rot(tmp_path):
    """Default reduce-on-plateau transform (fed valid_loss_rot when K > 0) runs and logs the rot keys."""
    from karml.cli.make.make_training import main_loop, parse_train_args

    _toy_npz(tmp_path / "train.npz", 40, 0)
    _toy_npz(tmp_path / "valid.npz", 8, 1)
    cfg = tmp_path / "p.yaml"
    cfg.write_text("\n".join([
        f"data: {tmp_path / 'train.npz'}", f"valid_data: {tmp_path / 'valid.npz'}", f"ckpt_dir: {tmp_path / 'ck'}",
        "tag: p", "batch_size: 4", "num_epochs: 1", "learning_rate: 0.001", "max_steps: 20", "eval_every_steps: 10",
        "export_best_json: true", "save_every_epoch: false", "best: false", "valid_rot_augment: 2", "rot_augment: true",
        "features: 8", "max_degree: 0", "num_iterations: 1", "num_basis_functions: 4", "n_res: 1", "cutoff: 5.0",
        "max_atomic_number: 8", "zbl: false", "charges: false", "use_energy_bias: true", "quiet: true", "seed: 0",
    ]) + "\n")
    main_loop(parse_train_args(["--config", str(cfg)]))
    hist = json.loads((tmp_path / "ck" / "p_history.json").read_text())["history"]
    assert [h["step"] for h in hist] == [10, 20] and all("valid_loss_rot" in h for h in hist)


# --------------------------------------------------------------------------------------------- trainer
def _toy_npz(path, n, seed):
    """Triatomic O-H-H toy set with a harmonic energy (eV) and exact forces (as in test_physnet_step_cosine)."""
    rng = np.random.default_rng(seed)
    pad = 3
    R = np.zeros((n, pad, 3))
    R[:, 1, 0] = 0.96
    R[:, 2, 1] = 0.96
    R += rng.normal(scale=0.05, size=R.shape)
    dd = R[:, :, None, :] - R[:, None, :, :]
    r = np.linalg.norm(dd + np.eye(pad)[..., None], axis=-1)
    k, r0 = 2.0, 1.2
    mask = 1.0 - np.eye(pad)
    E = 0.5 * 0.5 * k * ((r - r0) ** 2 * mask).sum(axis=(1, 2))
    F = -(k * ((r - r0) * mask / r)[..., None] * dd).sum(axis=2)
    Z = np.tile(np.array([8, 1, 1]), (n, 1))
    np.savez(path, R=R, Z=Z, N=np.full(n, 3), E=E[:, None], F=F)


def _run(tmp_path, tag, extra=(), lr="0.001"):
    from karml.cli.make.make_training import main_loop, parse_train_args

    if not (tmp_path / "train.npz").exists():
        _toy_npz(tmp_path / "train.npz", 40, 0)
        _toy_npz(tmp_path / "valid.npz", 8, 1)
    cfg = tmp_path / f"{tag}.yaml"
    cfg.write_text(
        "\n".join([
            f"data: {tmp_path / 'train.npz'}", f"valid_data: {tmp_path / 'valid.npz'}",
            f"ckpt_dir: {tmp_path / tag}", f"tag: {tag}", "batch_size: 4", "num_epochs: 1",
            f"learning_rate: {lr}", "max_steps: 50", "eval_every_steps: 10",
            "schedule_fn: cosine_steps", "lr_warmup_steps: 10", "lr_alpha: 0.1", "transform: none",
            "export_best_json: true", "save_every_epoch: false", "best: false",
            "features: 8", "max_degree: 1", "num_iterations: 1", "num_basis_functions: 4",
            "n_res: 1", "cutoff: 5.0", "max_atomic_number: 8", "zbl: false", "charges: false",
            "use_energy_bias: true", "quiet: true", "seed: 0", *extra,
        ]) + "\n"
    )
    main_loop(parse_train_args(["--config", str(cfg)]))
    return json.loads((tmp_path / tag / f"{tag}_history.json").read_text())


VALID_KEYS = ("valid_loss", "valid_energy_mae", "valid_forces_mae")


def test_yaml_key_registered(tmp_path):
    from karml.cli.make.make_training import parse_train_args

    data = tmp_path / "d.npz"
    data.write_text("")
    cfg = tmp_path / "t.yaml"
    cfg.write_text(f"data: {data}\nvalid_rot_augment: 4\n")
    assert parse_train_args(["--config", str(cfg)]).valid_rot_augment == 4
    cfg.write_text(f"data: {data}\n")
    assert parse_train_args(["--config", str(cfg)]).valid_rot_augment == 0


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vrot")
    return {
        "old": _run(tmp, "old"),
        "k0": _run(tmp, "k0", ["valid_rot_augment: 0"]),
        "k2": _run(tmp, "k2", ["valid_rot_augment: 2"]),
        "k2f": _run(tmp, "k2f", ["valid_rot_augment: 2", "objective: valid_forces_mae"]),
    }


def test_k0_reproduces_old_validation_exactly(runs):
    old, k0 = runs["old"]["history"], runs["k0"]["history"]
    assert len(old) == len(k0) == 5
    for a, b in zip(old, k0):
        assert set(a) == set(b)
        assert not any(k.endswith("_rot") or k.endswith("_rot_max") for k in a)
        for k in a:
            if k != "wall_s":
                assert a[k] == b[k], k
    assert runs["old"]["best"] == runs["k0"]["best"]


def test_smoke_k2_writes_rot_keys_and_selects_on_rot_mean(runs):
    hist = runs["k2"]["history"]
    assert [h["step"] for h in hist] == [10, 20, 30, 40, 50]
    for h in hist:
        for k in VALID_KEYS + ("valid_dipole_mae",):
            assert f"{k}_rot" in h and f"{k}_rot_max" in h
            assert h[f"{k}_rot_max"] >= h[f"{k}_rot"] - 1e-12
    # transform: none and best: false -> training does not depend on validation, so the unrotated values
    # of the K=2 run equal the K=0 run's exactly (the unrotated validation path is unchanged)
    for a, b in zip(runs["old"]["history"], hist):
        for k in VALID_KEYS + ("train_loss",):
            assert a[k] == b[k], k
    best = runs["k2"]["best"]
    obj = best["objective"]  # CLI default valid_loss; selection uses <objective>_rot
    assert obj in VALID_KEYS
    rot_vals = [h[f"{obj}_rot"] for h in hist]
    assert best["value"] == pytest.approx(min(rot_vals), rel=1e-6)
    assert best["step"] == hist[int(np.argmin(rot_vals))]["step"]
    assert f"{obj}_rot" in best and "valid_forces_mae_rot" in best


def test_forces_objective_selects_on_rotated_forces_mae(runs):
    hist, best = runs["k2f"]["history"], runs["k2f"]["best"]
    assert best["objective"] == "valid_forces_mae"
    rot_vals = [h["valid_forces_mae_rot"] for h in hist]
    assert best["value"] == pytest.approx(min(rot_vals), rel=1e-6)
    assert best["step"] == hist[int(np.argmin(rot_vals))]["step"]


def test_random_init_rotated_equals_unrotated(tmp_path):
    """learning_rate 0: the EMA params stay at the random init. E and the loss (E MSE + force MSE, both
    rotation invariant) must agree to float32 tolerance. The per-component force MAE is not rotation invariant
    (|M e|_1 != |e|_1), so it is only checked to be of the same size."""
    hist = _run(tmp_path, "r0", ["valid_rot_augment: 3"], lr="0.0")["history"]
    for h in hist:
        assert h["valid_energy_mae_rot"] == pytest.approx(h["valid_energy_mae"], rel=1e-4, abs=1e-6)
        assert h["valid_energy_mae_rot_max"] == pytest.approx(h["valid_energy_mae"], rel=1e-4, abs=1e-6)
        assert h["valid_loss_rot"] == pytest.approx(h["valid_loss"], rel=1e-4, abs=1e-6)
        assert h["valid_forces_mae_rot"] == pytest.approx(h["valid_forces_mae"], rel=0.3)


# --------------------------------------------------------------------------------------------- eval scripts
def _harmonic(R, Z, N, k=0.3, r0=2.0):
    """Exactly equivariant toy model on padded arrays: pairwise harmonic energy (eV) and forces over real atoms."""
    R = np.asarray(R, float)
    real = (np.asarray(Z) > 0).astype(float)
    dd = R[:, :, None, :] - R[:, None, :, :]
    pad = R.shape[1]
    r = np.linalg.norm(dd + np.eye(pad)[None, ..., None], axis=-1)
    m = real[:, :, None] * real[:, None, :] * (1 - np.eye(pad))[None]
    r = np.where(m > 0, r, 1.0)  # padding pairs
    E = 0.25 * k * ((r - r0) ** 2 * m).sum(axis=(1, 2))
    F = -(k * ((r - r0) * m / r)[..., None] * dd).sum(axis=2)
    return E, F


def _toy_dcm(path, n_dim=12, seed=0):
    """DCM-shaped (5 atoms per monomer, pad 10) toy dimers + their fragments, labels = model + noise."""
    rng = np.random.default_rng(seed)
    mono = rng.normal(scale=0.9, size=(2 * n_dim, 5, 3))
    shift = np.zeros((n_dim, 1, 3)); shift[:, 0, 0] = rng.uniform(3.0, 7.0, n_dim)  # canonical frame: along x
    R = np.zeros((3 * n_dim, 10, 3)); Z = np.zeros((3 * n_dim, 10), int)
    kind = np.zeros(3 * n_dim, int); uid = np.empty(3 * n_dim, object)
    fragA = np.empty(3 * n_dim, object); fragB = np.empty(3 * n_dim, object)
    for i in range(n_dim):
        R[i, :5] = mono[2 * i]; R[i, 5:] = mono[2 * i + 1] + shift[i]; Z[i] = [6, 1, 1, 17, 17] * 2; kind[i] = 1
        for j, which in ((n_dim + 2 * i, 0), (n_dim + 2 * i + 1, 1)):
            R[j, :5] = R[i, 5 * which:5 * which + 5]; Z[j, :5] = [6, 1, 1, 17, 17]
            uid[j] = f"m{j}"
        uid[i] = f"d{i}"; fragA[i] = f"m{n_dim + 2 * i}"; fragB[i] = f"m{n_dim + 2 * i + 1}"
    N = np.where(kind == 1, 10, 5)
    E, F = _harmonic(R, Z, N)
    E = E + rng.normal(scale=0.01, size=E.shape)
    F = F + rng.normal(scale=0.02, size=F.shape) * (Z > 0)[..., None]
    F[..., 0] += 0.05 * (Z > 0)  # anisotropic label error (x only), like a canonical-frame bias
    r_com = np.full(len(E), np.nan); r_com[:n_dim] = shift[:, 0, 0]
    np.savez(path, R=R, Z=Z, N=N, E=E, F=F, kind=kind, r_com=r_com, uid=uid, fragA=fragA, fragB=fragB)
    return n_dim


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for m in ("scalecommon", "labelsets", "eval_run", "eval_liquid"):
        sys.modules.pop(m, None)
    import eval_liquid
    import eval_run
    import scalecommon

    return scalecommon, eval_run, eval_liquid


def test_eval_rot_toy_npz(tmp_path, scripts):
    sc, er, el = scripts
    n_dim = _toy_dcm(tmp_path / "toy.npz")
    d = dict(np.load(tmp_path / "toy.npz", allow_pickle=True))
    E0, F0 = _harmonic(d["R"], d["Z"], d["N"])

    # rot_predict / pred_delta: an exactly equivariant model shows no rotated-vs-unrotated difference
    rots, Er, Fr = sc.rot_predict(_harmonic, d["R"], d["Z"], d["N"], 4)
    assert rots.shape == (4, len(E0), 3, 3) and Er.shape == (4, len(E0))
    np.testing.assert_array_equal(rots[1], fixed_rotations(len(E0), 1))
    pdlt = sc.pred_delta(E0, F0, rots, Er, Fr, d["N"])
    assert pdlt["E_absmax"] < 1e-9 and pdlt["F_absmax"] < 1e-9

    # eval_run.rot_block (July-test path; E_int from a fragment pool)
    pool_E = E0[n_dim:] + 0.003
    fa = np.full(len(E0), -1); fb = np.full(len(E0), -1)
    fa[:n_dim] = np.arange(0, 2 * n_dim, 2); fb[:n_dim] = np.arange(1, 2 * n_dim, 2)
    base = sc.metrics("dcm", d, E0, F0, mono_E_pred=E0[n_dim:], mono_E_ref=pool_E, fa=fa, fb=fb)
    Em_r = sc.rot_predict(_harmonic, d["R"][n_dim:], d["Z"][n_dim:], d["N"][n_dim:], 4)[1]
    rb = er.rot_block("dcm", d, E0, F0, _harmonic, 4, Em_r, pool_E, fa, fb, base=base)
    assert rb["K"] == 4 and rb["seed"] == sc.ROT_SEED
    delta = rb["max_abs_delta"]
    assert delta["all"]["E_MAE"] < 1e-9 and delta["E_int"]["MAE"] < 1e-9
    assert delta["all"]["F_RMSE"] < 1e-9                    # invariant metric
    assert delta["all"]["F_MAE"] > 1e-4                     # component MAE sees the x-biased label error
    assert rb["mean"]["all"]["F_MAE"] <= rb["max"]["all"]["F_MAE"]
    # deterministic: same numbers on a second call
    assert er.rot_block("dcm", d, E0, F0, _harmonic, 4, Em_r, pool_E, fa, fb, base=base) == rb

    # eval_liquid.rot_liquid (liquid-test path; fragments by uid, E_int / F_int labels)
    d["E_int"] = np.zeros(len(E0)); d["F_int"] = np.zeros_like(F0)
    dim = np.arange(n_dim)
    ia = n_dim + 2 * dim; ib = ia + 1
    d["E_int"][dim] = d["E"][dim] - d["E"][ia] - d["E"][ib]
    d["F_int"][dim, :5] = d["F"][dim, :5] - d["F"][ia, :5]; d["F_int"][dim, 5:] = d["F"][dim, 5:] - d["F"][ib, :5]
    uids = sorted(str(u) for u in d["uid"][n_dim:])
    ix = {u: k for k, u in enumerate(uids)}
    rows = np.array([int(u[1:]) for u in uids])
    Rm, Zm, PN = d["R"][rows], d["Z"][rows], d["N"][rows]
    Em, Fm = _harmonic(Rm, Zm, PN)
    base_l, _ = el.liquid_metrics("dcm", d, E0, F0, Em, Fm, ix, 0.0)
    rl = el.rot_liquid("dcm", d, E0, F0, Em, Fm, Rm, Zm, PN, ix, 0.0, _harmonic, 4, base=base_l)
    dl = rl["max_abs_delta"]
    assert dl["E_int"]["MAE"] < 1e-9 and dl["dimer"]["E"]["MAE"] < 1e-9
    assert dl["F_int"]["RMSE"] < 1e-9 and dl["dimer"]["F"]["RMSE"] < 1e-9
    assert rl["pred_delta"]["F_absmax"] < 1e-9 and rl["pred_delta_fragments"]["F_absmax"] < 1e-9
    assert set(rl) >= {"K", "seed", "frame", "mean", "max", "max_abs_delta", "pred_delta"}
