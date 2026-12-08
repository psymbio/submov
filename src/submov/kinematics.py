"""Position and velocity traces of a fitted decomposition."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .min_jerk import minimum_jerk_position_1d, parameters_as_matrix, submovement_velocities

__all__ = ["prepare_submovement_kinematics"]


def prepare_submovement_kinematics(
    parameters: ArrayLike,
    dimensions: int,
    t: ArrayLike | None = None,
    initial_positions: ArrayLike | None = None,
) -> dict[str, Any]:
    """Evaluate every submovement's velocity and position on a time base.

    Submovements are sorted by onset and chained: each one starts where the
    amplitudes of all earlier ones add up to, so the summed position is the
    position of the reconstructed movement.

    Parameters
    ----------
    parameters : array_like
        Flat or 2D parameters, ``[t0, D, A_1..A_d]`` per submovement.
    dimensions : int
        Number of spatial dimensions ``d`` (1, 2 or 3).
    t : array_like, optional
        Time base.  Defaults to 100 points from the first onset to the last
        end.
    initial_positions : array_like, shape (d,), optional
        Position before the first submovement; defaults to the origin.

    Returns
    -------
    dict
        ``numSubmovements``
            Number of submovements ``n``.
        ``t0``, ``D``, ``A``
            Onsets ``(n,)``, durations ``(n,)`` and amplitudes ``(n, d)``,
            sorted by onset.
        ``starts``
            Start position of each submovement, shape ``(n, d)``.
        ``t``
            The time base, shape ``(n_samples,)``.
        ``vel``
            Velocity of each submovement, shape ``(n, n_samples, d)``.
        ``pos``
            Absolute position of each submovement (it stays at its start
            before the onset and at its end afterwards), same shape.
        ``sumPos``
            Position of the reconstructed movement, shape ``(n_samples, d)``.

    Raises
    ------
    ValueError
        If ``dimensions`` is not 1, 2 or 3, or the number of parameters is
        not a multiple of ``d + 2``.
    """
    matrix = parameters_as_matrix(parameters, dimensions)
    matrix = matrix[np.argsort(matrix[:, 0]), :]
    num = matrix.shape[0]
    t0, duration, amplitude = matrix[:, 0], matrix[:, 1], matrix[:, 2:]

    if initial_positions is None:
        initial_positions = np.zeros(dimensions)
    initial_positions = np.asarray(initial_positions, dtype=float).reshape(dimensions)

    starts = np.zeros((num, dimensions))
    if num:
        starts[0, :] = initial_positions
        starts[1:, :] = initial_positions + np.cumsum(amplitude[:-1, :], axis=0)

    if t is None:
        t = np.linspace(np.min(t0), np.max(t0 + duration), 100)
    t = np.asarray(t, dtype=float)

    vel = submovement_velocities(matrix, t, dimensions)
    pos = np.zeros((num, t.size, dimensions))
    for s in range(num):
        for axis in range(dimensions):
            pos[s, :, axis] = minimum_jerk_position_1d(t0[s], duration[s], amplitude[s, axis], starts[s, axis], t)

    # Each trace after the first is taken relative to its own start so that
    # the sum is the position of the whole movement.
    relative = pos.copy()
    relative[1:] -= starts[1:, None, :]

    return {
        "numSubmovements": num,
        "t0": t0,
        "D": duration,
        "A": amplitude,
        "starts": starts,
        "t": t,
        "vel": vel,
        "pos": pos,
        "sumPos": np.sum(relative, axis=0),
    }
