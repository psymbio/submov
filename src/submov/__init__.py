"""Decompose movements into minimum-jerk submovements in 1D, 2D and 3D.

The package fits a sum of minimum-jerk velocity bells to a measured velocity
profile and returns the onset, duration and amplitude of each bell.

Typical use::

    import numpy as np
    from submov import decompose_2d, decompose_2d_windows

    # one short movement, known number of submovements
    error, parameters, fit = decompose_2d(time, velocity, num_submovements=2, seed=0)
    parameters = parameters.reshape(-1, 4)          # t0, D, Ax, Ay

    # a long recording
    _, _, _, result = decompose_2d_windows(time, velocity, seed=0)
    result["t0s"], result["Ds"], result["Axs"], result["Ays"]

Plotting helpers live in :mod:`submov.plotting` and are not imported here, so
``import submov`` does not import Matplotlib.
"""

from __future__ import annotations

from .constraints import (
    DEFAULT_FITTING_CONSTRAINTS,
    remove_non_optimizer_constraints,
    resolve_fitting_constraints,
    resolve_pair_cancellation_penalty,
)
from .decompose import (
    calculate_error_mj_1d,
    calculate_error_mj_2d,
    calculate_error_mj_3d,
    decompose_1d,
    decompose_2d,
    decompose_3d,
)
from .engine import decompose_nd
from .io import load_tablet_csv_directory
from .kinematics import prepare_submovement_kinematics
from .metrics import calculate_overlap, calculate_relative_onset
from .min_jerk import (
    minimum_jerk_acceleration_1d,
    minimum_jerk_basis,
    minimum_jerk_jerk_1d,
    minimum_jerk_position_1d,
    minimum_jerk_position_2d,
    minimum_jerk_position_3d,
    minimum_jerk_velocity_1d,
    minimum_jerk_velocity_2d,
    minimum_jerk_velocity_3d,
    parameters_as_matrix,
    reconstruct_velocity,
    submovement_velocities,
)
from .objective import MinimumJerkObjective
from .windows import decompose_1d_windows, decompose_2d_windows, decompose_3d_windows

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # decomposition
    "decompose_1d",
    "decompose_2d",
    "decompose_3d",
    "decompose_1d_windows",
    "decompose_2d_windows",
    "decompose_3d_windows",
    "decompose_nd",
    # cost function
    "MinimumJerkObjective",
    "calculate_error_mj_1d",
    "calculate_error_mj_2d",
    "calculate_error_mj_3d",
    # constraints
    "DEFAULT_FITTING_CONSTRAINTS",
    "resolve_fitting_constraints",
    "resolve_pair_cancellation_penalty",
    "remove_non_optimizer_constraints",
    # model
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
    # analysis helpers
    "prepare_submovement_kinematics",
    "calculate_overlap",
    "calculate_relative_onset",
    "load_tablet_csv_directory",
]
