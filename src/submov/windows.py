"""Decompose long recordings window by window.

A long recording cannot be fitted in one go: the number of submovements is
unknown and the optimisation becomes harder with every submovement added.
The functions here slide a window over the recording instead:

1. Take ``window_size`` seconds of data starting at the current position.
2. Subtract the velocity of submovements that were accepted in earlier
   windows and are still running.
3. Fit every count in ``submovement_range`` and choose one (see *Choosing the
   number of submovements* below).
4. Accept the submovements that end inside the window.  If some end later,
   the next window starts at the earliest onset among those, so they are
   fitted again with more data; otherwise it starts where this one ended.

Choosing the number of submovements
-----------------------------------
The first count (in the order given) whose cost is ``<= criteria`` is used.
If there is none, the first with cost ``<= 0.05``; failing that, the first
with cost ``< 0.1``; failing that, the count with the lowest cost.
"""

from __future__ import annotations

import logging
import time as _wall_time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .decompose import _decompose
from .engine import Seed, resolve_random_source
from .min_jerk import submovement_velocities

__all__ = ["decompose_1d_windows", "decompose_2d_windows", "decompose_3d_windows"]

FloatArray = NDArray[np.float64]
Range = tuple[float, float]

logger = logging.getLogger(__name__)


def _choose_submovement_index(errors: ArrayLike, criteria: float) -> int | None:
    """Index of the submovement count to keep, given the cost of each count.

    ``None`` if no count could be fitted (every cost is ``nan``).
    """
    errors = np.atleast_1d(np.asarray(errors, dtype=float))
    if np.all(np.isnan(errors)):
        return None
    for threshold, strict in ((criteria, False), (0.05, False), (0.1, True)):
        candidates = np.where(errors < threshold if strict else errors <= threshold)[0]
        if candidates.size:
            return int(candidates[0])
    return int(np.nanargmin(errors))


def _velocity_2d(parameters: ArrayLike, t: FloatArray, dimensions: int) -> FloatArray:
    """Summed velocity as an ``(n_samples, dimensions)`` array, also in 1D."""
    return submovement_velocities(parameters, t, dimensions).sum(axis=0)


def _run_windows(
    time: ArrayLike,
    vel: ArrayLike,
    amplitude_ranges: Sequence[Range],
    submovement_range: Sequence[int],
    criteria: float,
    window_size: float,
    fitting_constraints: Mapping[str, Any] | None,
    seed: Seed,
    gradient: str,
    verbose: bool,
):
    dimensions = len(amplitude_ranges)
    width = dimensions + 2
    time = np.asarray(time, dtype=float)
    vel = np.asarray(vel, dtype=float)
    if time.ndim != 1 or time.size == 0:
        raise ValueError("time must be a non-empty 1D array")
    if dimensions == 1:
        vel = vel.reshape(-1, 1)
    if vel.ndim != 2 or vel.shape != (time.size, dimensions):
        raise ValueError(f"vel must have shape ({time.size}, {dimensions}) to match time")
    if not window_size > 0:
        raise ValueError("window_size must be > 0")
    counts = [int(count) for count in submovement_range]
    if not counts:
        raise ValueError("submovement_range must contain at least one count")
    random_source = resolve_random_source(seed)

    accepted_rows: list[FloatArray] = []  # every accepted submovement, in order found
    startwindows: list[float] = []
    endwindows: list[float] = []
    best_errors: list[float] = []
    best_parameters: list[FloatArray] = []
    best_velocity: list[FloatArray] = []

    wall_start = _wall_time.time()
    total = float(time[-1] - time[0])
    current_window_start = float(time[0])
    window_number = 0
    while current_window_start < time[-1]:
        window_number += 1
        current_window_end = min(current_window_start + window_size, float(time[-1]))
        startwindows.append(current_window_start)
        endwindows.append(current_window_end)

        idx = np.where((time >= current_window_start) & (time <= current_window_end))[0]
        if idx.size == 0:
            break
        t_segment = time[idx]
        v_segment = vel[idx, :].copy()

        # Remove submovements from earlier windows that are still running.
        for row in accepted_rows:
            if row[0] + row[1] > current_window_start:
                v_segment -= _velocity_2d(row, t_segment, dimensions)

        errors, candidates, _ = _decompose(
            t_segment - t_segment[0],
            v_segment if dimensions > 1 else v_segment[:, 0],
            counts,
            amplitude_ranges,
            fitting_constraints,
            random_source,
            gradient,
        )
        if len(counts) == 1:
            errors, candidates = [errors], [candidates]

        chosen = _choose_submovement_index(errors, criteria)
        if chosen is None:
            # The window is too short for any of the candidate counts.
            accepted = np.empty((0, width))
            next_window_start = current_window_end
        else:
            params = np.asarray(candidates[chosen], dtype=float).reshape(counts[chosen], width).copy()
            params[:, 0] += t_segment[0]
            keep = params[:, 0] + params[:, 1] <= current_window_end
            if np.all(keep):
                next_window_start = current_window_end
            else:
                next_window_start = float(np.min(params[~keep, 0]))
                if next_window_start <= current_window_start:
                    # Deferring would not move the window forward: accept everything.
                    keep[:] = True
                    next_window_start = current_window_end
                else:
                    endwindows[-1] = next_window_start
            accepted = params[keep, :]

        if accepted.shape[0] == 0:
            best_errors.append(np.nan)
            best_parameters.append(np.array([]))
            best_velocity.append(np.zeros((t_segment.size, dimensions)))
        else:
            reconstructed = _velocity_2d(accepted, t_segment, dimensions)
            denominator = float(np.sum(v_segment**2)) or 1.0
            best_errors.append(float(np.sum((reconstructed - v_segment) ** 2) / denominator))
            best_parameters.append(accepted.ravel())
            best_velocity.append(reconstructed)
            accepted_rows.extend(accepted)

        processed = endwindows[-1] - time[0]
        if verbose or logger.isEnabledFor(logging.INFO):
            elapsed = _wall_time.time() - wall_start
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            percent = 0.0 if total <= 0 else processed / total * 100
            message = (
                f"Finished window {window_number}, time since start: {int(hours)} hours, "
                f"{int(minutes)} minutes, {int(round(seconds))} seconds, "
                f"processed {percent:.1f}% ({processed:.3f} seconds from {total:.3f} seconds)"
            )
            logger.info(message)
            if verbose:
                print(message)

        if next_window_start >= time[-1] or processed >= total - 0.01:
            break
        current_window_start = next_window_start

    table = np.vstack(accepted_rows) if accepted_rows else np.empty((0, width))
    t0s, durations, amplitudes = table[:, 0], table[:, 1], table[:, 2:]

    # (n_samples, n_submovements, dimensions)
    velocities = np.transpose(submovement_velocities(table, time, dimensions), (1, 0, 2))
    reconstructed = velocities.sum(axis=1)

    decomposition: dict[str, Any] = {
        "t0s": t0s.copy(),
        "Ds": durations.copy(),
        "endtimes": t0s + durations,
        "time": time,
        "vel": vel[:, 0] if dimensions == 1 else vel,
        "startwindows": np.asarray(startwindows),
        "endwindows": np.asarray(endwindows),
        "submovementsVelocity": velocities[:, :, 0] if dimensions == 1 else velocities,
        "reconstructedVelocity": reconstructed[:, 0] if dimensions == 1 else reconstructed,
    }
    if dimensions == 1:
        decomposition["As"] = amplitudes[:, 0].copy()
        decomposition["parameters"] = table.ravel().copy()
    else:
        for axis, key in enumerate(("Axs", "Ays", "Azs")[:dimensions]):
            decomposition[key] = amplitudes[:, axis].copy()

    return best_errors, best_parameters, best_velocity, decomposition


def decompose_1d_windows(
    time: ArrayLike,
    vel: ArrayLike,
    submovement_range: Sequence[int] = (1, 2, 3, 4),
    a_rng: Range = (-5.0, 5.0),
    criteria: float = -np.inf,
    window_size: float = 3.0,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
    verbose: bool = False,
):
    """Decompose a long 1D velocity recording with a sliding window.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced.  The recording may start at
        any time; reported onsets are on this time base.
    vel : array_like, shape (n_samples,)
        Measured velocity.
    submovement_range : sequence of int, default (1, 2, 3, 4)
        Candidate numbers of submovements per window, tried in this order.
    a_rng : (float, float), default (-5.0, 5.0)
        Allowed range of the amplitude.
    criteria : float, optional
        Cost at or below which a count is accepted straight away.  The
        default (``-inf``) leaves the choice to the built-in 0.05 / 0.1
        thresholds described in :mod:`submov.windows`.
    window_size : float, default 3.0
        Length of each window in seconds.
    fitting_constraints : dict, optional
        See :mod:`submov.constraints`.
    seed : None, int, Generator or RandomState, optional
        Source of the random starting points for every window.  ``None``
        uses NumPy's global random state; pass an ``int`` for reproducible
        results.
    gradient : {'analytic', 'finite-difference'}, default 'analytic'
        See :func:`submov.decompose_1d`.
    verbose : bool, default False
        Print one progress line per window.  The same line is always sent to
        the ``submov.windows`` logger at ``INFO`` level.

    Returns
    -------
    best_errors : list of float
        One entry per window: squared error of the accepted submovements
        relative to that window's (residual) velocity, ``nan`` if none were
        accepted.
    best_parameters : list of ndarray
        One flat ``[t0, D, A, ...]`` vector per window with the submovements
        accepted in it (empty if none); onsets are on the recording's time
        base.
    best_velocity : list of ndarray
        One ``(window_samples, 1)`` array per window: summed velocity of the
        submovements accepted in it.
    decomposition : dict
        The combined result, with keys

        ``t0s``, ``Ds``, ``endtimes``
            Onset, duration and end time of every submovement, in the order
            they were accepted.
        ``As``
            Amplitude of every submovement.
        ``parameters``
            The same as a flat ``[t0, D, A, ...]`` vector.
        ``time``, ``vel``
            The inputs.
        ``startwindows``, ``endwindows``
            Start and (possibly shortened) end of every window.
        ``submovementsVelocity``
            Velocity of every submovement on ``time``, shape
            ``(n_samples, n_submovements)``.
        ``reconstructedVelocity``
            Their sum, shape ``(n_samples,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from submov import decompose_1d_windows, reconstruct_velocity
    >>> t = np.arange(0.0, 6.0, 0.01)
    >>> truth = [0.3, 0.6, 1.0, 2.0, 0.5, -0.8, 4.2, 0.7, 0.6]
    >>> v = reconstruct_velocity(truth, t, 1)
    >>> _, _, _, result = decompose_1d_windows(t, v, seed=0)
    >>> np.round(result["t0s"], 1)
    array([0.3, 2. , 4.2])
    """
    return _run_windows(
        time, vel, [a_rng], submovement_range, criteria, window_size, fitting_constraints, seed, gradient, verbose
    )


def decompose_2d_windows(
    time: ArrayLike,
    vel: ArrayLike,
    submovement_range: Sequence[int] = (1, 2, 3, 4),
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
    criteria: float = -np.inf,
    window_size: float = 3.0,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
    verbose: bool = False,
):
    """Decompose a long 2D velocity recording with a sliding window.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced.
    vel : array_like, shape (n_samples, 2)
        Measured ``(vx, vy)``.
    submovement_range : sequence of int, default (1, 2, 3, 4)
        Candidate numbers of submovements per window, tried in this order.
    x_rng : (float, float), default (-5.0, 5.0)
        Allowed range of the x amplitude.
    y_rng : (float, float), default (0.1, 5.0)
        Allowed range of the y amplitude.  **The default only allows positive
        y amplitudes**; pass e.g. ``(-5.0, 5.0)`` for unconstrained data.
    criteria, window_size, fitting_constraints, seed, gradient, verbose
        See :func:`decompose_1d_windows`.

    Returns
    -------
    best_errors, best_parameters, best_velocity : list
        Per-window results as for :func:`decompose_1d_windows`, with
        ``[t0, D, Ax, Ay]`` per submovement and velocities of shape
        ``(window_samples, 2)``.
    decomposition : dict
        As for :func:`decompose_1d_windows`, except that the amplitudes are
        under ``Axs`` and ``Ays`` (there is no ``As`` or ``parameters`` key),
        ``submovementsVelocity`` has shape ``(n_samples, n_submovements, 2)``
        and ``reconstructedVelocity`` has shape ``(n_samples, 2)``.
    """
    return _run_windows(
        time,
        vel,
        [x_rng, y_rng],
        submovement_range,
        criteria,
        window_size,
        fitting_constraints,
        seed,
        gradient,
        verbose,
    )


def decompose_3d_windows(
    time: ArrayLike,
    vel: ArrayLike,
    submovement_range: Sequence[int] = (1, 2, 3, 4),
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
    z_rng: Range = (-5.0, 5.0),
    criteria: float = -np.inf,
    window_size: float = 3.0,
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    seed: Seed = None,
    gradient: str = "analytic",
    verbose: bool = False,
):
    """Decompose a long 3D velocity recording with a sliding window.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Sample times in seconds, evenly spaced.
    vel : array_like, shape (n_samples, 3)
        Measured ``(vx, vy, vz)``.
    submovement_range : sequence of int, default (1, 2, 3, 4)
        Candidate numbers of submovements per window, tried in this order.
    x_rng, z_rng : (float, float), default (-5.0, 5.0)
        Allowed ranges of the x and z amplitudes.
    y_rng : (float, float), default (0.1, 5.0)
        Allowed range of the y amplitude.  **The default only allows positive
        y amplitudes**; pass e.g. ``(-5.0, 5.0)`` for unconstrained data.
    criteria, window_size, fitting_constraints, seed, gradient, verbose
        See :func:`decompose_1d_windows`.

    Returns
    -------
    best_errors, best_parameters, best_velocity : list
        Per-window results as for :func:`decompose_1d_windows`, with
        ``[t0, D, Ax, Ay, Az]`` per submovement and velocities of shape
        ``(window_samples, 3)``.
    decomposition : dict
        As for :func:`decompose_1d_windows`, except that the amplitudes are
        under ``Axs``, ``Ays`` and ``Azs`` (there is no ``As`` or
        ``parameters`` key), ``submovementsVelocity`` has shape
        ``(n_samples, n_submovements, 3)`` and ``reconstructedVelocity`` has
        shape ``(n_samples, 3)``.
    """
    return _run_windows(
        time,
        vel,
        [x_rng, y_rng, z_rng],
        submovement_range,
        criteria,
        window_size,
        fitting_constraints,
        seed,
        gradient,
        verbose,
    )
