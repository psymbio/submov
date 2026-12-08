"""Minimum-jerk submovement kinematics in one, two and three dimensions.

A minimum-jerk submovement is a point-to-point movement that starts at time
``t0``, lasts ``duration`` seconds and covers ``amplitude`` (a signed distance
per axis).  With normalised time ``tau = (t - t0) / duration`` its kinematics
on ``0 <= tau <= 1`` are

.. math::

    x(t) &= x_0 + A\\,(10\\tau^3 - 15\\tau^4 + 6\\tau^5) \\\\
    v(t) &= \\frac{A}{D}\\,(30\\tau^2 - 60\\tau^3 + 30\\tau^4) \\\\
    a(t) &= \\frac{A}{D^2}\\,(60\\tau - 180\\tau^2 + 120\\tau^3) \\\\
    j(t) &= \\frac{A}{D^3}\\,(60 - 360\\tau + 360\\tau^2)

Outside that interval the velocity, acceleration and jerk are zero and the
position is constant (``x0`` before, ``x0 + A`` after).

The velocity profile is a symmetric bell whose integral is ``A`` and whose peak,
reached at ``t0 + duration / 2``, is ``1.875 * A / duration``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "minimum_jerk_basis",
    "minimum_jerk_position_1d",
    "minimum_jerk_velocity_1d",
    "minimum_jerk_acceleration_1d",
    "minimum_jerk_jerk_1d",
    "minimum_jerk_position_2d",
    "minimum_jerk_velocity_2d",
    "minimum_jerk_position_3d",
    "minimum_jerk_velocity_3d",
    "parameters_as_matrix",
    "submovement_velocities",
    "reconstruct_velocity",
]

FloatArray = NDArray[np.float64]


def minimum_jerk_basis(
    t0: float, duration: float, t: ArrayLike
) -> tuple[FloatArray, NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], FloatArray, FloatArray]:
    """Evaluate the unit minimum-jerk position and velocity polynomials.

    Parameters
    ----------
    t0 : float
        Onset time of the submovement.
    duration : float
        Duration of the submovement (must be non-zero).
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    nt : ndarray
        Normalised time ``(t - t0) / duration``.
    active, before, after : ndarray of bool
        Masks for samples inside (``0 <= nt <= 1``), before and after the
        submovement.
    position_basis : ndarray
        ``10 nt^3 - 15 nt^4 + 6 nt^5``; multiply by the amplitude.
    velocity_basis : ndarray
        ``30 nt^2 - 60 nt^3 + 30 nt^4``; multiply by ``amplitude / duration``.

    Notes
    -----
    The two polynomials are evaluated everywhere, including outside the
    submovement where they are not meaningful; use the masks to select.
    """
    t = np.asarray(t, dtype=float)
    nt = (t - t0) / duration
    active = (nt >= 0) & (nt <= 1)
    before = nt < 0
    after = nt > 1

    position_basis = -15 * nt**4 + 6 * nt**5 + 10 * nt**3
    velocity_basis = 30 * nt**2 - 60 * nt**3 + 30 * nt**4

    return nt, active, before, after, position_basis, velocity_basis


def minimum_jerk_position_1d(t0: float, duration: float, amplitude: float, x0: float, t: ArrayLike) -> FloatArray:
    """Position of a single 1D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    amplitude : float
        Signed distance covered by the submovement.
    x0 : float
        Position before the submovement starts.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    ndarray
        Position, same shape as ``t``: ``x0`` before the submovement and
        ``x0 + amplitude`` after it.
    """
    nt, active, before, after, position_basis, _ = minimum_jerk_basis(t0, duration, t)
    x = np.zeros_like(nt)
    x[active] = amplitude * position_basis[active] + x0
    x[before] = x0
    x[after] = x0 + amplitude
    return x


def minimum_jerk_velocity_1d(t0: float, duration: float, amplitude: float, t: ArrayLike) -> FloatArray:
    """Velocity of a single 1D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    amplitude : float
        Signed distance covered by the submovement.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    ndarray
        Velocity, same shape as ``t``; zero outside ``[t0, t0 + duration]``.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 1.0, 5)
    >>> np.round(minimum_jerk_velocity_1d(0.0, 1.0, 2.0, t), 4)
    array([0.    , 2.1094, 3.75  , 2.1094, 0.    ])
    """
    nt, active, _, _, _, velocity_basis = minimum_jerk_basis(t0, duration, t)
    velocity = np.zeros_like(nt)
    velocity[active] = amplitude / duration * velocity_basis[active]
    return velocity


def minimum_jerk_acceleration_1d(t0: float, duration: float, amplitude: float, t: ArrayLike) -> FloatArray:
    """Acceleration of a single 1D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    amplitude : float
        Signed distance covered by the submovement.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    ndarray
        Acceleration, same shape as ``t``; zero outside ``[t0, t0 + duration]``.
    """
    nt, active, _, _, _, _ = minimum_jerk_basis(t0, duration, t)
    acc = np.zeros_like(nt)
    acc[active] = amplitude / (duration**2) * (60 * nt[active] - 180 * nt[active] ** 2 + 120 * nt[active] ** 3)
    return acc


def minimum_jerk_jerk_1d(t0: float, duration: float, amplitude: float, t: ArrayLike) -> FloatArray:
    """Jerk of a single 1D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    amplitude : float
        Signed distance covered by the submovement.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    ndarray
        Jerk, same shape as ``t``; zero outside ``[t0, t0 + duration]``.  The
        jerk is discontinuous at both ends of the submovement.
    """
    nt, active, _, _, _, _ = minimum_jerk_basis(t0, duration, t)
    jerk = np.zeros_like(nt)
    jerk[active] = amplitude / (duration**3) * (60 - 360 * nt[active] + 360 * nt[active] ** 2)
    return jerk


def minimum_jerk_position_2d(
    t0: float, duration: float, ax: float, ay: float, x0: float, y0: float, t: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Position of a single 2D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    ax, ay : float
        Signed distance covered along x and y.
    x0, y0 : float
        Position before the submovement starts.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    x, y : ndarray
        Position along each axis, same shape as ``t``.
    """
    x = minimum_jerk_position_1d(t0, duration, ax, x0, t)
    y = minimum_jerk_position_1d(t0, duration, ay, y0, t)
    return x, y


def minimum_jerk_velocity_2d(
    t0: float, duration: float, ax: float, ay: float, t: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Velocity of a single 2D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    ax, ay : float
        Signed distance covered along x and y.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    vx, vy : ndarray
        Velocity along each axis, same shape as ``t``.
    speed : ndarray
        Tangential velocity ``sqrt(vx**2 + vy**2)``.  For a single straight
        submovement this is itself a minimum-jerk bell of amplitude
        ``sqrt(ax**2 + ay**2)``.
    """
    vx = minimum_jerk_velocity_1d(t0, duration, ax, t)
    vy = minimum_jerk_velocity_1d(t0, duration, ay, t)
    speed = minimum_jerk_velocity_1d(t0, duration, np.sqrt(ax**2 + ay**2), t)
    return vx, vy, speed


def minimum_jerk_position_3d(
    t0: float,
    duration: float,
    ax: float,
    ay: float,
    az: float,
    x0: float,
    y0: float,
    z0: float,
    t: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Position of a single 3D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    ax, ay, az : float
        Signed distance covered along x, y and z.
    x0, y0, z0 : float
        Position before the submovement starts.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    x, y, z : ndarray
        Position along each axis, same shape as ``t``.
    """
    x = minimum_jerk_position_1d(t0, duration, ax, x0, t)
    y = minimum_jerk_position_1d(t0, duration, ay, y0, t)
    z = minimum_jerk_position_1d(t0, duration, az, z0, t)
    return x, y, z


def minimum_jerk_velocity_3d(
    t0: float, duration: float, ax: float, ay: float, az: float, t: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Velocity of a single 3D minimum-jerk submovement.

    Parameters
    ----------
    t0, duration : float
        Onset time and duration.
    ax, ay, az : float
        Signed distance covered along x, y and z.
    t : array_like
        Times at which to evaluate.

    Returns
    -------
    vx, vy, vz : ndarray
        Velocity along each axis, same shape as ``t``.
    speed : ndarray
        Tangential velocity ``sqrt(vx**2 + vy**2 + vz**2)``.
    """
    vx = minimum_jerk_velocity_1d(t0, duration, ax, t)
    vy = minimum_jerk_velocity_1d(t0, duration, ay, t)
    vz = minimum_jerk_velocity_1d(t0, duration, az, t)
    speed = minimum_jerk_velocity_1d(t0, duration, np.sqrt(ax**2 + ay**2 + az**2), t)
    return vx, vy, vz, speed


def parameters_as_matrix(parameters: ArrayLike, dimensions: int) -> FloatArray:
    """Reshape a parameter vector to one row per submovement.

    Parameters
    ----------
    parameters : array_like
        Flat vector ``[t0, D, A_1..A_d, t0, D, A_1..A_d, ...]`` or an array
        that already has one row per submovement.
    dimensions : int
        Number of spatial dimensions ``d`` (1, 2 or 3).

    Returns
    -------
    ndarray, shape (n_submovements, dimensions + 2)
        Columns are onset, duration, then one amplitude per axis.

    Raises
    ------
    ValueError
        If the number of values is not a multiple of ``dimensions + 2``.
    """
    if dimensions not in (1, 2, 3):
        raise ValueError("dimensions must be 1, 2, or 3")
    flat = np.asarray(parameters, dtype=float).ravel()
    width = dimensions + 2
    if flat.size % width != 0:
        raise ValueError(f"The parameters vector must have a length that is a multiple of {width}")
    return flat.reshape(-1, width)


def submovement_velocities(parameters: ArrayLike, t: ArrayLike, dimensions: int) -> FloatArray:
    """Velocity of every submovement on a common time base.

    Parameters
    ----------
    parameters : array_like
        Submovement parameters, see :func:`parameters_as_matrix`.
    t : array_like, shape (n_samples,)
        Times at which to evaluate.
    dimensions : int
        Number of spatial dimensions (1, 2 or 3).

    Returns
    -------
    ndarray, shape (n_submovements, n_samples, dimensions)
        ``out[i, :, k]`` is the velocity of submovement ``i`` along axis ``k``.
    """
    matrix = parameters_as_matrix(parameters, dimensions)
    t = np.asarray(t, dtype=float)
    out = np.zeros((matrix.shape[0], t.size, dimensions))
    for i, row in enumerate(matrix):
        for k in range(dimensions):
            out[i, :, k] = minimum_jerk_velocity_1d(row[0], row[1], row[2 + k], t)
    return out


def reconstruct_velocity(parameters: ArrayLike, t: ArrayLike, dimensions: int) -> FloatArray:
    """Sum of all submovement velocities: the model's prediction.

    Parameters
    ----------
    parameters : array_like
        Submovement parameters, see :func:`parameters_as_matrix`.
    t : array_like, shape (n_samples,)
        Times at which to evaluate.
    dimensions : int
        Number of spatial dimensions (1, 2 or 3).

    Returns
    -------
    ndarray
        Shape ``(n_samples,)`` when ``dimensions == 1``, otherwise
        ``(n_samples, dimensions)``.
    """
    total = submovement_velocities(parameters, t, dimensions).sum(axis=0)
    return total[:, 0] if dimensions == 1 else total
