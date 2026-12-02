"""Fixed-step cosine training for physnet-train (no reduce_on_plateau).

Covers: the ``cosine_steps`` schedule at known steps, ``transform: none``,
the callable-schedule / transform pass-through (they used to be silently
replaced), the YAML keys, and a 50-step CPU smoke run of the step-based loop
with best/final JSON export.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
optax = pytest.importorskip("optax")

from karml.models.physnetjax.physnetjax.training.optimizer import (  # noqa: E402
    get_optimizer,
    make_schedule,
)

PEAK = 5e-4
S = 300_000
WARM = 1_000
ALPHA = 0.01


def _cos(step):
    """Reference: linear warmup, then cosine to ALPHA*PEAK at step S."""
    if step < WARM:
        return PEAK * step / WARM
    t = min(step - WARM, S - WARM) / (S - WARM)
    end = ALPHA * PEAK
    return end + (PEAK - end) * 0.5 * (1 + math.cos(math.pi * t))


@pytest.mark.parametrize("step", [0, 1, 500, 999, 1000, 1001, 50_000, 150_500, 299_999, 300_000, 400_000])
def test_cosine_steps_values(step):
    sched = make_schedule("cosine_steps", PEAK, warmup_steps=WARM, decay_steps=S, alpha=ALPHA)
    assert float(sched(step)) == pytest.approx(_cos(step), rel=1e-5, abs=1e-12)


def test_cosine_steps_landmarks():
    _, _, sched, _ = get_optimizer(
        learning_rate=PEAK, schedule_fn="cosine_steps", transform="none",
        warmup_steps=WARM, decay_steps=S, alpha=ALPHA,
    )
    assert float(sched(0)) == 0.0
    assert float(sched(WARM)) == pytest.approx(PEAK, rel=1e-6)
    mid = WARM + (S - WARM) // 2
    assert float(sched(mid)) == pytest.approx(0.5 * (PEAK + ALPHA * PEAK), rel=1e-4)
    # decay_steps counts the warmup: LR reaches alpha*peak exactly at the last step
    assert float(sched(S)) == pytest.approx(ALPHA * PEAK, rel=1e-5)
    assert float(sched(2 * S)) == pytest.approx(ALPHA * PEAK, rel=1e-5)


def test_cosine_steps_without_warmup_and_validation():
    s = make_schedule("cosine_steps", 1.0, warmup_steps=0, decay_steps=100, alpha=0.1)
    assert float(s(0)) == pytest.approx(1.0)
    assert float(s(50)) == pytest.approx(0.55, rel=1e-5)
    assert float(s(100)) == pytest.approx(0.1, rel=1e-5)
    with pytest.raises(ValueError):
        make_schedule("cosine_steps", 1.0, decay_steps=None)
    with pytest.raises(ValueError):
        make_schedule("cosine_steps", 1.0, warmup_steps=10, decay_steps=10)


def test_legacy_cosine_default_and_override():
    _, _, s, _ = get_optimizer(learning_rate=1.0, schedule_fn="cosine")
    assert float(s(5000)) == pytest.approx(0.3, rel=1e-5)  # historical 5000 / 0.3
    _, _, s, _ = get_optimizer(learning_rate=1.0, schedule_fn="cosine", decay_steps=100, alpha=0.0)
    assert float(s(100)) == pytest.approx(0.0, abs=1e-7)


def test_callable_schedule_is_not_replaced():
    custom = optax.schedules.linear_schedule(1.0, 0.0, 10)
    _, _, s, _ = get_optimizer(learning_rate=123.0, schedule_fn=custom)
    assert float(s(5)) == pytest.approx(0.5)


@pytest.mark.parametrize("tr", ["none", "identity", "off", False])
def test_transform_none_disables_plateau(tr):
    _, transform, _, _ = get_optimizer(learning_rate=1e-3, transform=tr)
    params = {"w": jax.numpy.ones(3)}
    state = transform.init(params)
    assert float(state.scale) == 1.0
    for v in [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]:
        _, state = transform.update(updates=params, state=state, value=v)
    assert float(state.scale) == 1.0


def test_transform_default_is_still_plateau():
    """transform=None keeps the historical reduce_on_plateau (other trainers rely on it)."""
    _, transform, _, _ = get_optimizer(learning_rate=1e-3, transform=None)
    params = {"w": jax.numpy.ones(3)}
    state = transform.init(params)
    for _ in range(40):
        _, state = transform.update(updates=params, state=state, value=10.0)
    assert float(state.scale) < 1.0


def test_transform_object_is_not_replaced():
    custom = optax.contrib.reduce_on_plateau(factor=0.5, patience=1, cooldown=0, accumulation_size=1)
    _, transform, _, _ = get_optimizer(learning_rate=1e-3, transform=custom)
    assert transform is custom


def test_yaml_keys(tmp_path):
    from karml.cli.make.make_training import parse_train_args

    data = tmp_path / "d.npz"
    data.write_text("")
    cfg = tmp_path / "t.yaml"
    cfg.write_text(
        f"data: {data}\nmax_steps: 300000\neval_every_steps: 2000\nschedule_fn: cosine_steps\n"
        "lr_warmup_steps: 1000\nlr_alpha: 0.01\ntransform: none\nexport_best_json: true\n"
    )
    a = parse_train_args(["--config", str(cfg)])
    assert (a.max_steps, a.eval_every_steps, a.schedule_fn, a.lr_warmup_steps, a.lr_alpha, a.transform) == (
        300000, 2000, "cosine_steps", 1000, 0.01, "none")
    assert a.export_best_json is True and a.lr_decay_steps is None


def _toy_npz(path, n, seed):
    """Triatomic O-H-H toy set with a harmonic energy (eV) and exact forces."""
    rng = np.random.default_rng(seed)
    pad = 3
    R = np.zeros((n, pad, 3))
    R[:, 1, 0] = 0.96
    R[:, 2, 1] = 0.96
    R += rng.normal(scale=0.05, size=R.shape)
    d = R[:, :, None, :] - R[:, None, :, :]
    r = np.linalg.norm(d + np.eye(pad)[..., None], axis=-1)
    k, r0 = 2.0, 1.2
    mask = 1.0 - np.eye(pad)
    E = 0.5 * 0.5 * k * ((r - r0) ** 2 * mask).sum(axis=(1, 2))
    F = -(k * ((r - r0) * mask / r)[..., None] * d).sum(axis=2)
    Z = np.tile(np.array([8, 1, 1]), (n, 1))
    np.savez(path, R=R, Z=Z, N=np.full(n, 3), E=E[:, None], F=F)


def test_step_loop_smoke_50_steps(tmp_path):
    """50 optimizer steps exactly, eval blocks at 20/40/50, LR follows the schedule, JSONs written."""
    from karml.cli.make.make_training import main_loop, parse_train_args

    _toy_npz(tmp_path / "train.npz", 40, 0)   # 10 steps per pass at batch 4 -> 5 reshuffled passes
    _toy_npz(tmp_path / "valid.npz", 8, 1)
    cfg = tmp_path / "t.yaml"
    cfg.write_text(
        "\n".join([
            f"data: {tmp_path / 'train.npz'}", f"valid_data: {tmp_path / 'valid.npz'}",
            f"ckpt_dir: {tmp_path / 'ck'}", "tag: smoke", "batch_size: 4", "num_epochs: 1",
            "learning_rate: 0.001", "max_steps: 50", "eval_every_steps: 20",
            "schedule_fn: cosine_steps", "lr_warmup_steps: 10", "lr_alpha: 0.1", "transform: none",
            "export_best_json: true", "save_every_epoch: false", "best: false",
            "features: 8", "max_degree: 0", "num_iterations: 1", "num_basis_functions: 4",
            "n_res: 1", "cutoff: 5.0", "max_atomic_number: 8", "zbl: false", "charges: false",
            "use_energy_bias: true", "quiet: true", "seed: 0",
        ]) + "\n"
    )
    args = parse_train_args(["--config", str(cfg)])
    main_loop(args)

    hist = json.loads((tmp_path / "ck" / "smoke_history.json").read_text())
    steps = [h["step"] for h in hist["history"]]
    assert steps == [20, 40, 50]
    sched = make_schedule("cosine_steps", 1e-3, warmup_steps=10, decay_steps=50, alpha=0.1)
    for h in hist["history"]:
        assert h["lr"] == pytest.approx(float(sched(h["step"] - 1)), rel=1e-5)
    assert hist["best"]["step"] in steps
    for name in ("smoke_best.json", "smoke_final.json"):
        d = json.loads((tmp_path / "ck" / name).read_text())
        assert set(d) == {"params", "config"} and d["config"]["features"] == 8
    # no orbax checkpoints when save_every_epoch/best are off
    run_dirs = list((tmp_path / "ck").glob("smoke-*"))
    assert all(not list(rd.glob("epoch-*")) for rd in run_dirs)
