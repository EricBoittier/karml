"""Random-rotation augmentation of PhysNet training batches (``rot_augment``), as used by ``physnet-train``.

Checks on ``prepare_batches_fast`` (the default fat-batch path): every structure is rotated by one SO(3) matrix,
pairwise distances are unchanged, forces transform as R.F, dipoles as R.D, quadrupoles as R Q R^T, energies and
padding atoms are untouched, the rotations are orthonormal with det +1 and differ between steps, and switching the
augmentation off reproduces the old batches exactly.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

from karml.models.physnetjax.physnetjax.data.batches import prepare_batches_fast
from karml.utils.rotations import rotate_batched_quadrupoles, sample_random_rotations

NA, PAD, B, NS = 3, 4, 4, 16
KEYS = ["R", "Z", "N", "F", "E", "D", "Q"]


def _data(seed=0, q_flat=False):
    rng = np.random.default_rng(seed)
    R = np.zeros((NS, PAD, 3)); R[:, :NA] = rng.normal(size=(NS, NA, 3)) * 1.3
    F = np.zeros((NS, PAD, 3)); F[:, :NA] = rng.normal(size=(NS, NA, 3))
    Z = np.zeros((NS, PAD), np.int32); Z[:, :NA] = [8, 1, 1]
    Q = rng.normal(size=(NS, 3, 3)); Q = Q + Q.transpose(0, 2, 1)
    Q -= np.eye(3)[None] * np.trace(Q, axis1=1, axis2=2)[:, None, None] / 3
    return {"R": R, "Z": Z, "N": np.full(NS, NA, np.int32), "F": F, "E": rng.normal(size=(NS, 1)),
            "D": rng.normal(size=(NS, 3)), "Q": Q.reshape(NS, 9) if q_flat else Q}


def _batches(data, rot, key=0):
    return prepare_batches_fast(jax.random.PRNGKey(key), data, B, num_atoms=PAD, data_keys=KEYS,
                                rot_augment=rot, rot_perturbation=1.0)


def _rot_from_positions(r0, r1):
    """Least-squares M with r1 = r0 @ M^T (real atoms only)."""
    M, *_ = np.linalg.lstsq(r0, r1, rcond=None)
    return M.T


def test_sampled_rotations_are_proper_and_uniformish():
    rots = np.asarray(sample_random_rotations(jax.random.PRNGKey(0), num=100, perturbation=1.0))
    np.testing.assert_allclose(rots @ rots.transpose(0, 2, 1), np.broadcast_to(np.eye(3), rots.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rots), 1.0, atol=1e-5)
    # uniform on SO(3): the mean rotation matrix tends to zero
    assert np.abs(rots.mean(0)).max() < 0.3


def test_augmentation_off_reproduces_old_batches_exactly():
    d = _data()
    a = prepare_batches_fast(jax.random.PRNGKey(0), d, B, num_atoms=PAD, data_keys=KEYS)
    b = _batches(d, rot=False)
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))


@pytest.mark.parametrize("q_flat", [False, True])
def test_rotated_batch_is_consistent(q_flat):
    d = _data(1, q_flat=q_flat)
    base, aug = _batches(d, False), _batches(d, True)
    mats = []
    for b0, b1 in zip(base, aug):
        R0 = np.asarray(b0["R"]).reshape(B, PAD, 3); R1 = np.asarray(b1["R"]).reshape(B, PAD, 3)
        F0 = np.asarray(b0["F"]).reshape(B, PAD, 3); F1 = np.asarray(b1["F"]).reshape(B, PAD, 3)
        np.testing.assert_array_equal(np.asarray(b0["E"]), np.asarray(b1["E"]))           # E unchanged
        np.testing.assert_array_equal(np.asarray(b0["Z"]), np.asarray(b1["Z"]))
        np.testing.assert_array_equal(R1[:, NA:], 0.0)                                       # padding stays zero
        np.testing.assert_array_equal(F1[:, NA:], 0.0)
        for i in range(B):
            M = _rot_from_positions(R0[i, :NA], R1[i, :NA])
            mats.append(M)
            np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-4)                       # orthonormal
            assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-4)                          # proper rotation
            dd0 = np.linalg.norm(R0[i, :NA, None] - R0[i, None, :NA], axis=-1)
            dd1 = np.linalg.norm(R1[i, :NA, None] - R1[i, None, :NA], axis=-1)
            np.testing.assert_allclose(dd1, dd0, atol=1e-5)                                  # distances preserved
            np.testing.assert_allclose(F1[i, :NA], F0[i, :NA] @ M.T, atol=1e-4)              # F -> R.F
            np.testing.assert_allclose(np.asarray(b1["D"])[i], M @ np.asarray(b0["D"])[i], atol=1e-4)   # D -> R.D
            q0 = np.asarray(b0["Q"])[i].reshape(3, 3); q1 = np.asarray(b1["Q"])[i].reshape(3, 3)
            np.testing.assert_allclose(q1, M @ q0 @ M.T, atol=1e-4)                          # Q -> R Q R^T
            assert np.asarray(b1["Q"]).shape == np.asarray(b0["Q"]).shape
    mats = np.array(mats)
    assert np.abs(mats[0] - mats[B]).max() > 1e-2                                           # new rotation per step


def test_quadrupole_helper_shapes():
    rots = sample_random_rotations(jax.random.PRNGKey(3), num=2)
    q = np.random.default_rng(0).normal(size=(2, 3, 3))
    out = np.asarray(rotate_batched_quadrupoles(q, rots))
    flat = np.asarray(rotate_batched_quadrupoles(q.reshape(2, 9), rots))
    np.testing.assert_allclose(flat.reshape(2, 3, 3), out, atol=1e-6)
    r = np.asarray(rots)
    np.testing.assert_allclose(out[0], r[0] @ q[0] @ r[0].T, atol=1e-5)
