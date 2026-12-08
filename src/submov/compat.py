"""Historic function names, kept so that old notebooks keep running.

Before this package existed the code lived in a module called
``movement_decompose_2d`` whose functions used capitalised suffixes
(``decompose_2D``, ``plot_submovements_2D``, ...) and returned the parameters
as a 2D array.  Replacing

.. code-block:: python

    from movement_decompose_2d import decompose_2D, plot_submovements_2D

with

.. code-block:: python

    from submov.compat import decompose_2D, plot_submovements_2D

is the only change such code needs.  New code should use the functions in
:mod:`submov` directly.

Importing this module imports Matplotlib.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .decompose import decompose_1d, decompose_2d, decompose_3d
from .plotting import (
    plot_position,
    plot_submovements_1d,
    plot_submovements_2d,
    plot_submovements_3d,
    plot_velocity,
    plot_velocity_and_reconstruction_2d,
)
from .windows import decompose_1d_windows, decompose_2d_windows, decompose_3d_windows

__all__ = [
    "plot_position",
    "plot_velocity",
    "decompose_1D",
    "decompose_2D",
    "decompose_3D",
    "plot_submovements_1D",
    "plot_submovements_2D",
    "plot_submovements_3D",
    "plot_velocity_and_reconstruction_2D",
    "decompose_1d",
    "decompose_2d",
    "decompose_3d",
    "decompose_1d_windows",
    "decompose_2d_windows",
    "decompose_3d_windows",
]

Range = tuple[float, float]


def decompose_1D(time: ArrayLike, vel: ArrayLike, n_sub_movement: int = 4, a_rng: Range = (-5.0, 5.0)):
    """Fit ``n_sub_movement`` 1D submovements; returns ``(error, parameters[n, 3])``."""
    best_error, best_parameters, _ = decompose_1d(time, vel, num_submovements=n_sub_movement, a_rng=a_rng)
    return best_error, np.asarray(best_parameters).reshape(-1, 3)


def decompose_2D(
    time: ArrayLike,
    vel: ArrayLike,
    n_sub_movement: int = 4,
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
):
    """Fit ``n_sub_movement`` 2D submovements; returns ``(error, parameters[n, 4])``."""
    best_error, best_parameters, _ = decompose_2d(time, vel, num_submovements=n_sub_movement, x_rng=x_rng, y_rng=y_rng)
    return best_error, np.asarray(best_parameters).reshape(-1, 4)


def decompose_3D(
    time: ArrayLike,
    vel: ArrayLike,
    n_sub_movement: int = 4,
    x_rng: Range = (-5.0, 5.0),
    y_rng: Range = (0.1, 5.0),
    z_rng: Range = (-5.0, 5.0),
):
    """Fit ``n_sub_movement`` 3D submovements; returns ``(error, parameters[n, 5])``."""
    best_error, best_parameters, _ = decompose_3d(
        time, vel, num_submovements=n_sub_movement, x_rng=x_rng, y_rng=y_rng, z_rng=z_rng
    )
    return best_error, np.asarray(best_parameters).reshape(-1, 5)


def plot_submovements_1D(parameters, t=None, plot_type: int = 1, x0: float = 0.0):
    """Old name of :func:`submov.plotting.plot_submovements_1d`; same arguments and result."""
    return plot_submovements_1d(parameters, t=t, plot_type=plot_type, x0=x0)


def plot_submovements_2D(parameters, t=None, plot_type: int = 1, x0: float = 0.0, y0: float = 0.0):
    """Old name of :func:`submov.plotting.plot_submovements_2d`; same arguments and result."""
    return plot_submovements_2d(parameters, t=t, plot_type=plot_type, x0=x0, y0=y0)


def plot_velocity_and_reconstruction_2D(velocity, parameters, t=None, x0: float = 0.0, y0: float = 0.0):
    """Old name of :func:`submov.plotting.plot_velocity_and_reconstruction_2d`; same arguments and result."""
    return plot_velocity_and_reconstruction_2d(velocity, parameters, t=t, x0=x0, y0=y0)


def plot_submovements_3D(parameters, t=None, plot_type: int = 1, x0: float = 0.0, y0: float = 0.0, z0: float = 0.0):
    """Old name of :func:`submov.plotting.plot_submovements_3d`; same arguments and result."""
    return plot_submovements_3d(parameters, t=t, plot_type=plot_type, x0=x0, y0=y0, z0=z0)
