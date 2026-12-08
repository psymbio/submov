"""Decompose one movement (or one window) into minimum-jerk submovements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import (
    remove_non_optimizer_constraints,
    resolve_fitting_constraints,
    resolve_pair_cancellation_penalty,
)
from .engine import Seed, decompose_nd, resolve_random_source
from .objective import MinimumJerkObjective

__all__ = [
    "decompose_1d",
    "decompose_2d",
    "decompose_3d",
    "calculate_error_mj_1d",
    "calculate_error_mj_2d",
    "calculate_error_mj_3d",
]

FloatArray = NDArray[np.float64]
Range = tuple[float, float]

_GRADIENT_MODES = ("analytic", "finite-difference")


def _calculate_error(parameters, time, vel, dimensions, timedelta, penalty_settings):
    vel = np.asarray(vel, dtype=float)
    if dimensions == 1:
        trajectory = vel[:, 0] if vel.ndim == 2 else vel
    else:
        if vel.ndim != 2 or vel.shape[1] < dimensions:
            raise ValueError(f"vel must have shape (N, {dimensions})")
        trajectory = vel[:, :dimensions]
    objective = MinimumJerkObjective(time, trajectory, timedelta, penalty_settings)
    return objective.error_and_fit(parameters)


def calculate_error_mj_1d(
    parameters: ArrayLike,
    time: ArrayLike,
    vel: ArrayLike,
    timedelta: float = 0.005,
    penalty_settings: Mapping[str, float] | None = None,
) -> tuple[float, FloatArray]:
    """Cost and reconstructed velocity of a 1D parameter vector.

    Parameters
    ----------
    parameters : array_like, shape (3 * n_submovements,)
        ``[t0, D, A]`` for every submovement.
    time : array_like, shape (n_samples,)
        Sample times.
    vel : array_like, shape (n_samples,)
        Measured velocity.
    timedelta : float, default 0.005
        Sampling interval used if the time base must be extended.
    penalty_settings : dict, optional
        Pair-cancellation penalty settings (``weight``, ``t0Sigma``,
        ``dSigma``).

    Returns
    -------
    epsilon : float
        The cost, see :mod:`submov.objective`.
    fit : ndarray
        Summed submovement velocity on the evaluation time base.
    """
    return _calculate_error(parameters, time, vel, 1, timedelta, penalty_settings)


def calculate_error_mj_2d(
    parameters: ArrayLike,
    time: ArrayLike,
    vel: ArrayLike,
    timedelta: float = 0.005,
    penalty_settings: Mapping[str, float] | None = None,
) -> tuple[float, FloatArray]:
    """Cost and reconstructed velocity of a 2D parameter vector.

    Parameters
    ----------
    parameters : array_like, shape (4 * n_submovements,)
        ``[t0, D, Ax, Ay]`` for every submovement.
    time : array_like, shape (n_samples,)
        Sample times.
    vel : array_like, shape (n_samples, 2)
        Measured velocity, one column per axis.
    timedelta : float, default 0.005
        Sampling interval used if the time base must be extended.
    penalty_settings : dict, optional
        Pair-cancellation penalty settings (``weight``, ``t0Sigma``,
        ``dSigma``).

    Returns
    -------
    epsilon : float
        The cost, see :mod:`submov.objective`.
    fit : ndarray, shape (n, 2)
        Summed submovement velocity on the evaluation time base.
    """

    return _calculate_error(parameters, time, vel, 2, timedelta, penalty_settings)


def calculate_error_mj_3d(
    parameters: ArrayLike,
    time: ArrayLike,
    vel: ArrayLike,
    timedelta: float = 0.005,
    penalty_settings: Mapping[str, float] | None = None,
) -> tuple[float, FloatArray]:
    """Cost and reconstructed velocity of a 3D parameter vector.

    Parameters
    ----------
    parameters : array_like, shape (5 * n_submovements,)
        ``[t0, D, Ax, Ay, Az]`` for every submovement.
    time : array_like, shape (n_samples,)
        Sample times.
    vel : array_like, shape (n_samples, 3)
        Measured velocity, one column per axis.
    timedelta : float, default 0.005
        Sampling interval used if the time base must be extended.
    penalty_settings : dict, optional
        Pair-cancellation penalty settings (``weight``, ``t0Sigma``,
        ``dSigma``).

    Returns
    -------
    epsilon : float
        The cost, see :mod:`submov.objective`.
    fit : ndarray, shape (n, 3)
        Summed submovement velocity on the evaluation time base.
    """

    return _calculate_error(parameters, time, vel, 3, timedelta, penalty_settings)


def _decompose(
    time: ArrayLike,
    vel: ArrayLike,
    num_submovements: int | Sequence[int] | None,
    amplitude_ranges: Sequence[Range],
    fitting_constraints: Mapping[str, Any] | None,
    seed: Seed,
    gradient: str,
):
    """Shared implementation of :func:`decompose_1d`, ``_2d`` and ``_3d``."""
    if gradient not in _GRADIENT_MODES:
        raise ValueError(f"gradient must be one of {_GRADIENT_MODES}, got {gradient!r}")
    dimensions = len(amplitude_ranges)

    fitting_constraints = {} if fitting_constraints is None else dict(fitting_constraints)
    optimizer_constraints = remove_non_optimizer_constraints(fitting_constraints)
    constraints = resolve_fitting_constraints(optimizer_constraints)
    penalty = resolve_pair_cancellation_penalty(fitting_constraints)

    time = np.asarray(time, dtype=float)
    vel = np.asarray(vel, dtype=float)
    if time.ndim != 1:
        raise ValueError("time must be 1D")
    if time.size == 0:
        raise ValueError("time must contain at least one sample")
    if len(time) != len(vel):
        raise ValueError("time and vel must have equal length")
    if dimensions == 1:
        if vel.ndim == 2 and vel.shape[1] == 1:
            vel = vel[:, 0]
        if vel.ndim != 1:
            raise ValueError("vel must have shape (N,) or (N, 1)")
    elif vel.ndim != 2 or vel.shape[1] != dimensions:
        raise ValueError(f"vel must have shape (N, {dimensions})")

    lower = [0.0, constraints["minDuration"]] + [float(r[0]) for r in amplitude_ranges]
    upper = [
        max(time[-1] - constraints["minOnsetSpacing"], constraints["minUpperBoundTime"]),
        constraints["maxDuration"],
    ] + [float(r[1]) for r in amplitude_ranges]

    objective = MinimumJerkObjective(time, vel, penalty=penalty)
    random_source = resolve_random_source(seed)

    def fit_one(count: int):
        return decompose_nd(
            time,
            int(count),
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            dimensions + 2,
            objective,
            objective.reconstruct,
            optimizer_constraints,
            value_and_gradient=objective.value_and_gradient if gradient == "analytic" else None,
            seed=random_source,
        )

    if num_submovements is None:
        num_submovements = [1, 2, 3, 4]
    if isinstance(num_submovements, (list, tuple, np.ndarray)):
        if len(num_submovements) == 1:
            return fit_one(num_submovements[0])
        errors, parameters, fits = [], [], []
        for count in num_submovements:
            error, params, fit = fit_one(count)
            errors.append(error)
            parameters.append(params)
            fits.append(fit)
        return np.array(errors), parameters, fits
    return fit_one(num_submovements)


def decompose_1d(
    time: ArrayLike,
    vel: ArrayLike,
    num_submovements: int | Sequence[int] | None = None,
    a_rng: Range = (-5.0, 5.0),
    criteria: float = -np.inf,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
):
    """Decompose a 1D velocity profile into minimum-jerk submovements.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced and **starting at 0** (onsets
        are searched from 0 up to ``time[-1] - minOnsetSpacing``).
    vel : array_like, shape (n_samples,) or (n_samples, 1)
        Measured velocity.
    num_submovements : int or sequence of int, optional
        Number of submovements to fit.  A sequence fits each count in turn;
        the default is ``[1, 2, 3, 4]``.
    a_rng : (float, float), default (-5.0, 5.0)
        Allowed range of the amplitude, in position units.
    criteria : float, optional
        Accepted for backward compatibility and ignored here.  It is used by
        :func:`submov.decompose_1d_windows` to choose between counts.
    fitting_constraints : dict, optional
        Overrides for the timing bounds, the number of restarts and the
        pair-cancellation penalty, see :mod:`submov.constraints`.
    seed : None, int, Generator or RandomState, optional
        Source of the random starting points.  ``None`` (default) uses
        NumPy's global random state; pass an ``int`` for a reproducible fit.
    gradient : {'analytic', 'finite-difference'}, default 'analytic'
        ``'analytic'`` uses the exact gradient of the cost.
        ``'finite-difference'`` lets SciPy estimate it numerically, which is
        what releases before 0.1 did; it is several times slower and is kept
        for comparison.

    Returns
    -------
    best_error : float or ndarray
        Lowest cost found.  An array with one entry per count when
        ``num_submovements`` is a sequence of more than one count.
    best_parameters : ndarray or list of ndarray
        Flat vector ``[t0, D, A, t0, D, A, ...]`` sorted by onset; reshape
        with ``.reshape(-1, 3)``.  A list with one vector per count for a
        sequence.
    best_fit : ndarray or list of ndarray
        Summed velocity of the fitted submovements.  It has ``n_samples``
        entries unless a fitted submovement ends after the last sample, in
        which case it is longer (see :mod:`submov.objective`).

    Raises
    ------
    ValueError
        If the inputs have inconsistent shapes, ``time`` is empty or not
        increasing, or a constraint is invalid.

    Notes
    -----
    A count that cannot fit in the window (more submovements than onsets
    spaced by ``minOnsetSpacing``) yields ``nan`` for all three outputs.

    Examples
    --------
    >>> import numpy as np
    >>> from submov import decompose_1d, reconstruct_velocity
    >>> t = np.arange(0.0, 1.5, 0.005)
    >>> v = reconstruct_velocity([0.1, 0.5, 1.0, 0.7, 0.6, -0.5], t, 1)
    >>> error, parameters, fit = decompose_1d(t, v, num_submovements=2, seed=0)
    >>> np.round(parameters.reshape(-1, 3), 2)
    array([[ 0.1,  0.5,  1. ],
           [ 0.7,  0.6, -0.5]])
    """
    return _decompose(time, vel, num_submovements, [a_rng], fitting_constraints, seed, gradient)


def decompose_2d(
    time: ArrayLike,
    vel: ArrayLike,
    num_submovements: int | Sequence[int] | None = None,
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
    criteria: float = -np.inf,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
):
    """Decompose a 2D velocity profile into minimum-jerk submovements.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced and starting at 0.
    vel : array_like, shape (n_samples, 2)
        Measured ``(vx, vy)``.
    num_submovements : int or sequence of int, optional
        Number of submovements to fit; default ``[1, 2, 3, 4]``.
    x_rng : (float, float), default (-5.0, 5.0)
        Allowed range of the x amplitude.
    y_rng : (float, float), default (0.1, 5.0)
        Allowed range of the y amplitude.  **The default only allows positive
        y amplitudes** (it comes from a task in which every movement goes
        forward); pass e.g. ``(-5.0, 5.0)`` for unconstrained data.
    criteria, fitting_constraints, seed, gradient
        See :func:`decompose_1d`.

    Returns
    -------
    best_error, best_parameters, best_fit
        As for :func:`decompose_1d`, with ``[t0, D, Ax, Ay]`` per submovement
        (reshape with ``.reshape(-1, 4)``) and a fit of shape ``(n, 2)``.

    Notes
    -----
    The 2D cost also compares the summed submovement speeds with the measured
    tangential speed.  See :mod:`submov.objective` for what this implies for
    overlapping submovements.
    """
    return _decompose(time, vel, num_submovements, [x_rng, y_rng], fitting_constraints, seed, gradient)


def decompose_3d(
    time: ArrayLike,
    vel: ArrayLike,
    num_submovements: int | Sequence[int] | None = None,
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
    z_rng: Range = (-5.0, 5.0),
    criteria: float = -np.inf,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
):
    """Decompose a 3D velocity profile into minimum-jerk submovements.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced and starting at 0.
    vel : array_like, shape (n_samples, 3)
        Measured ``(vx, vy, vz)``.
    num_submovements : int or sequence of int, optional
        Number of submovements to fit; default ``[1, 2, 3, 4]``.
    x_rng, z_rng : (float, float), default (-5.0, 5.0)
        Allowed ranges of the x and z amplitudes.
    y_rng : (float, float), default (0.1, 5.0)
        Allowed range of the y amplitude.  **The default only allows positive
        y amplitudes**; pass e.g. ``(-5.0, 5.0)`` for unconstrained data.
    criteria, fitting_constraints, seed, gradient
        See :func:`decompose_1d`.

    Returns
    -------
    best_error, best_parameters, best_fit
        As for :func:`decompose_1d`, with ``[t0, D, Ax, Ay, Az]`` per
        submovement (reshape with ``.reshape(-1, 5)``) and a fit of shape
        ``(n, 3)``.
    """
    return _decompose(time, vel, num_submovements, [x_rng, y_rng, z_rng], fitting_constraints, seed, gradient)
