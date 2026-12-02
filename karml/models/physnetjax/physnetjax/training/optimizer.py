"""Optimizer helpers for PhysNetJax training.

The real implementation depends on :mod:`jax` and :mod:`optax`.  During
documentation builds these heavy optional dependencies are not available, so we
provide lightweight stubs that fail lazily when the functionality is actually
used.
"""

from __future__ import annotations

from typing import Any

try:  # Optional imports needed only during actual training
    import jax.numpy as jnp  # type: ignore
    import optax  # type: ignore
    import optax.contrib  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in docs/tests
    jnp = None  # type: ignore[assignment]
    optax = None  # type: ignore[assignment]


if optax is not None and jnp is not None:  # pragma: no branch - keep runtime path fast

    base_learning_rate = 0.001

    base_schedule_fn = optax.schedules.warmup_exponential_decay_schedule(
        init_value=base_learning_rate,
        peak_value=base_learning_rate * 1.05,
        warmup_steps=10,
        transition_steps=10,
        decay_rate=0.999,
    )
    base_optimizer = optax.chain(
        #    optax.adaptive_grad_clip(1.0),
        optax.clip_by_global_norm(10.0),
        optax.amsgrad(learning_rate=base_schedule_fn, b1=0.9, b2=0.99, eps=1e-3),
    )

    base_transform = optax.contrib.reduce_on_plateau(
        patience=5,
        cooldown=5,
        factor=0.99,
        rtol=1e-4,
        accumulation_size=5,
        min_scale=0.01,
    )

else:  # pragma: no cover - executed when optional deps missing

    def _missing(*_args: Any, **_kwargs: Any) -> Any:
        raise ModuleNotFoundError("jax and optax are required for optimizer utilities")

    base_learning_rate = 0.001
    base_schedule_fn = _missing  # type: ignore[assignment]
    base_optimizer = _missing  # type: ignore[assignment]
    base_transform = _missing  # type: ignore[assignment]


NO_PLATEAU_TRANSFORMS = ("none", "identity", "off", "no_plateau", "constant")


def no_plateau_transform():
    """Identity LR-scale transform: state carries ``scale == 1`` forever.

    Drop-in for ``optax.contrib.reduce_on_plateau`` in the PhysNet training loop,
    which reads ``transform_state.scale`` every step and calls
    ``transform.update(updates=..., state=..., value=valid_loss)`` once per
    evaluation.  Selected with ``transform: none`` (YAML/CLI) or
    ``transform=False``.
    """
    if optax is None or jnp is None:
        raise ModuleNotFoundError("jax and optax are required for no_plateau_transform")
    from typing import NamedTuple

    class NoPlateauState(NamedTuple):
        scale: Any

    def init_fn(params):
        del params
        return NoPlateauState(scale=jnp.asarray(1.0, dtype=jnp.float32))

    def update_fn(updates, state, params=None, **extra_args):
        del params, extra_args
        return updates, state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def make_schedule(
    name: str,
    learning_rate: float,
    *,
    warmup_steps: int | None = None,
    decay_steps: int | None = None,
    alpha: float | None = None,
):
    """Build a named optax schedule.  ``cosine_steps`` is the fixed-step recipe.

    ``cosine_steps``: linear warmup 0 -> ``learning_rate`` over ``warmup_steps``,
    then cosine decay to ``alpha * learning_rate`` at step ``decay_steps``
    (``decay_steps`` counts the warmup, i.e. it is the total number of optimizer
    steps of the run; the LR stays at ``alpha * learning_rate`` afterwards).
    """
    if name == "cosine_steps":
        if decay_steps is None or int(decay_steps) <= 0:
            raise ValueError("schedule_fn 'cosine_steps' needs decay_steps > 0 (total optimizer steps)")
        warm = int(warmup_steps or 0)
        if warm >= int(decay_steps):
            raise ValueError(f"warmup_steps ({warm}) must be < decay_steps ({decay_steps})")
        a = 0.01 if alpha is None else float(alpha)
        if warm == 0:
            return optax.schedules.cosine_decay_schedule(
                init_value=learning_rate, decay_steps=int(decay_steps), alpha=a
            )
        return optax.schedules.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=learning_rate,
            warmup_steps=warm,
            decay_steps=int(decay_steps),
            end_value=a * learning_rate,
        )
    raise ValueError(f"unknown schedule name {name!r}")


def get_optimizer(
    learning_rate: float = 0.001,
    schedule_fn: Any = None,
    optimizer: Any = None,
    transform: Any = None,
    clip_global: bool | float = True,
    patience: int = 5,
    cooldown: int = 5,
    factor: float = 0.9,
    rtol: float = 1e-4,
    accumulation_size: int = 5,
    min_scale: float = 0.01,
    warmup_steps: int | None = None,
    decay_steps: int | None = None,
    alpha: float | None = None,
    **kwargs,
):
    """
    Create an optimizer with learning rate schedule and optional transforms.
    
    This function provides a flexible interface for creating optimizers with
    various learning rate schedules, gradient clipping, and plateau reduction.
    
    Parameters
    ----------
    learning_rate : float, optional
        Base learning rate, by default 0.001
    schedule_fn : optax.Schedule | str | None, optional
        Learning rate schedule function or string identifier, by default None
    optimizer : optax.GradientTransformation | str | None, optional
        Optimizer or string identifier, by default None
    transform : optax.GradientTransformation | str | None, optional
        Additional transform or string identifier, by default None
    clip_global : bool | float, optional
        Global gradient clipping value or boolean, by default True
    patience : int, optional
        Patience for plateau reduction, by default 5
    cooldown : int, optional
        Cooldown for plateau reduction, by default 5
    factor : float, optional
        Reduction factor for plateau reduction, by default 0.9
    rtol : float, optional
        Relative tolerance for plateau reduction, by default 1e-4
    accumulation_size : int, optional
        Accumulation size for plateau reduction, by default 5
    min_scale : float, optional
        Minimum scale for plateau reduction, by default 0.01
    **kwargs
        Additional keyword arguments
        
    Returns
    -------
    tuple
        (_optimizer, _transform, _schedule_fn, optimizer_kwargs) where:
        - _optimizer: Configured optimizer
        - _transform: Configured transform
        - _schedule_fn: Configured learning rate schedule
        - optimizer_kwargs: Dictionary of optimizer configuration
        
    Notes
    -----
    Supported schedule_fn strings:
    - 'warmup': Warmup exponential decay
    - 'cosine_annealing': Cosine annealing with restarts
    - 'exponential': Exponential decay
    - 'polynomial': Polynomial decay
    - 'cosine': Cosine decay
    - 'warmup_cosine': Warmup cosine decay
    - 'constant': Constant learning rate
    - 'cosine_steps': linear warmup (``warmup_steps``) then cosine decay to
      ``alpha * learning_rate`` at ``decay_steps`` (= total optimizer steps)

    ``transform``: None or 'reduce_on_plateau' -> optax.contrib.reduce_on_plateau
    (None keeps the historical default); 'none'/'identity'/'off' or False -> no
    plateau scaling (scale fixed at 1); an optax transform object is used as is.
    
    Supported optimizer strings:
    - 'adam': Adam optimizer
    - 'adamw': AdamW optimizer
    - 'amsgrad': AMSGrad optimizer
    """
    if optax is None or jnp is None:
        raise ModuleNotFoundError("jax and optax are required for get_optimizer")

    if isinstance(clip_global, bool):
        clip_global = 10.0 if clip_global else None
    elif isinstance(clip_global, float) and clip_global > 0:
        pass
    else:
        raise ValueError("clip_global must be a bool or positive float.")

    if schedule_fn is None:
        _schedule_fn = optax.schedules.constant_schedule(learning_rate)
    elif isinstance(schedule_fn, str):
        if schedule_fn == "warmup":
            _schedule_fn = optax.schedules.warmup_exponential_decay_schedule(
                init_value=learning_rate,
                peak_value=learning_rate * 3,
                warmup_steps=100,
                transition_steps=10,
                decay_rate=0.9999,
            )
        elif schedule_fn == "cosine_annealing":
            cosine_dicts = [
                {
                    "transition_steps": 5000,
                    "peak_value": learning_rate * 1.5,
                    "decay_steps": 5000,
                    "alpha": 0.3,
                }
                for _ in range(5)
            ]
            _schedule_fn = optax.schedules.sgdr_schedule(cosine_dicts=cosine_dicts)
        elif schedule_fn == "exponential":
            _schedule_fn = optax.schedules.exponential_decay_schedule(
                init_value=learning_rate, decay_rate=0.995
            )
        elif schedule_fn == "polynomial":
            _schedule_fn = optax.schedules.polynomial_decay_schedule(
                init_value=learning_rate, end_value=0.0, power=1.0, transition_steps=100
            )
        elif schedule_fn == "cosine":
            # Historical default 5000 steps / alpha 0.3; overridable now.
            _schedule_fn = optax.schedules.cosine_decay_schedule(
                init_value=learning_rate,
                decay_steps=int(decay_steps) if decay_steps else 5000,
                alpha=0.3 if alpha is None else float(alpha),
            )
        elif schedule_fn == "cosine_steps":
            _schedule_fn = make_schedule(
                "cosine_steps",
                learning_rate,
                warmup_steps=warmup_steps,
                decay_steps=decay_steps,
                alpha=alpha,
            )
        elif schedule_fn == "warmup_cosine":
            _schedule_fn = optax.schedules.warmup_cosine_decay_schedule(
                init_value=learning_rate,
                peak_value=learning_rate * 1.5,
                end_value=learning_rate * 0.1,
                warmup_steps=100,
                decay_steps=5000,
            )
        elif schedule_fn == "constant":
            _schedule_fn = optax.schedules.constant_schedule(learning_rate)
        else:
            raise ValueError(
                f"Invalid schedule_fn: {schedule_fn}. Must be None, a valid optax.Schedule object, "
                f"or one of the supported string options ('warmup', 'cosine_annealing', 'exponential', etc.)."
            )
    elif callable(schedule_fn):
        # A user-supplied optax schedule is used as is (it used to be silently
        # replaced by a constant schedule).
        _schedule_fn = schedule_fn
    else:
        raise ValueError(f"Invalid schedule_fn of type {type(schedule_fn).__name__}")

    if optimizer is None:
        _optimizer = optax.chain(
            optax.clip_by_global_norm(clip_global),
            optax.amsgrad(learning_rate=_schedule_fn, b1=0.9, b2=0.99, eps=1e-7),
        )
    elif isinstance(optimizer, str):
        _chain = []
        if clip_global:
            if not isinstance(clip_global, float):
                clip_global = 10.0
            _chain.append(optax.clip_by_global_norm(clip_global))
            # _chain.append(optax.adaptive_grad_clip(clip_global))
        if optimizer == "adam":
            _chain.append(optax.adam(learning_rate=_schedule_fn))
        elif optimizer == "adamw":
            _chain.append(optax.adamw(learning_rate=_schedule_fn))
        elif optimizer == "amsgrad":
            _chain.append(
                optax.amsgrad(learning_rate=_schedule_fn, b1=0.9, b2=0.99, eps=1e-3)
            )
        _optimizer = optax.chain(*_chain)
    else:
        _optimizer = optimizer
    # else:
    #     raise ValueError(
    #         f"Invalid optimizer: {optimizer}. Must be None, a valid optax.GradientTransformation object, "
    #         f"or one of the supported string options ('adam', 'adamw', 'amsgrad')."
    #     )

    if transform is False or (
        isinstance(transform, str) and transform.lower() in NO_PLATEAU_TRANSFORMS
    ):
        _transform = no_plateau_transform()
    elif transform is None:
        _transform = optax.contrib.reduce_on_plateau(
            patience=patience,
            cooldown=cooldown,
            factor=factor,
            rtol=rtol,
            accumulation_size=accumulation_size,
            min_scale=min_scale,
        )

    elif isinstance(transform, str):
        if transform == "reduce_on_plateau":
            _transform = optax.contrib.reduce_on_plateau(
                patience=5,
                cooldown=5,
                factor=0.9,
                rtol=1e-4,
                accumulation_size=5,
                min_scale=0.01,
            )
        else:
            raise ValueError(
                f"Invalid transform: {transform}. Must be None, a valid optax.GradientTransformation object, "
                f"or one of the supported string options ('reduce_on_plateau', 'none')."
            )

    elif hasattr(transform, "init") and hasattr(transform, "update"):
        # A user-supplied optax transform is used as is (it used to be silently
        # replaced by reduce_on_plateau).
        _transform = transform
    else:
        raise ValueError(f"Invalid transform of type {type(transform).__name__}")

    optimizer_kwargs = {
        "optimizer": optimizer,
        "optimized_chain": _optimizer,
        "schedule_fn": schedule_fn,
        "scheduling_function": _schedule_fn,
        "transform": transform,
        "reduce_transform": _transform,
        "clip_global": clip_global,
        "warmup_steps": warmup_steps,
        "decay_steps": decay_steps,
        "alpha": alpha,
        "b1": 0.9,
        "b2": 0.99,
        "eps": 1e-3,
    }

    return _optimizer, _transform, _schedule_fn, optimizer_kwargs


def cycled_cosine_annealing_schedule(init_lr, period=200):
    """
    Creates a cosine annealing learning rate schedule with repeated cycles.

    Creates a learning rate schedule that cycles through cosine annealing
    with decreasing peak values for each cycle.

    Parameters
    ----------
    init_lr : float
        Initial learning rate at the start of each cycle
    period : int, optional
        The number of steps in each cycle, by default 200
        
    Returns
    -------
    optax.Schedule
        A cycled cosine annealing learning rate schedule
        
    Notes
    -----
    The schedule creates 200 cycles by default, with each cycle having
    a peak value that decreases by 1% from the previous cycle.
    """
    # Adjust step to account for the starting step
    num_cycles = 200
    print(period, num_cycles)
    lr_schedule = optax.join_schedules(
        schedules=[
            optax.cosine_onecycle_schedule(
                transition_steps=period // 2,
                peak_value=init_lr * (0.99**i),
                div_factor=1.3,
                final_div_factor=1.6,
            )
            for i in range(num_cycles)
        ],
        boundaries=jnp.cumsum(jnp.array([period] * num_cycles)),
    )

    return lr_schedule
