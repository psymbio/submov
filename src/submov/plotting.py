"""Matplotlib helpers for trajectories and decomposed submovements.

Functions that take submovement ``parameters`` accept either a flat vector or
an array with one row per submovement, in the order ``[t0, D, A_1..A_d]``.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from .kinematics import prepare_submovement_kinematics
from .min_jerk import parameters_as_matrix, submovement_velocities

__all__ = [
    "plot_position",
    "plot_velocity",
    "plot_submovements_1d",
    "plot_submovements_2d",
    "plot_submovements_3d",
    "plot_velocity_and_reconstruction_2d",
    "plot_decomposition",
]

_AXIS_NAMES = ("x", "y", "z")
_AXIS_COLORS = ("b", "r", "g")
_SUM_STYLES = ("k--", "m--", "c--")


def _grid(n: int) -> tuple[Figure, np.ndarray, int, int]:
    """A near-square grid of ``n`` axes; unused axes are hidden."""
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(15, 15))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[n:]:
        ax.set_axis_off()
    return fig, axs, rows, cols


def plot_position(position: Sequence[ArrayLike], time: Sequence[ArrayLike], plot_type: int = 1, show: bool = True):
    """Plot the position of one or more movements, one panel each.

    Parameters
    ----------
    position : sequence of ndarray, shape (n_samples, 2)
        x/y position of each movement.
    time : sequence of ndarray, shape (n_samples,)
        Time base of each movement.
    plot_type : {1, 2}, default 1
        1 draws the path (y against x); 2 draws x and y against time.
    show : bool, default True
        Call ``matplotlib.pyplot.show()`` before returning.

    Returns
    -------
    matplotlib.figure.Figure
        The figure that was created.
    """
    if plot_type not in (1, 2):
        raise ValueError("Unknown plot type")

    n = len(position)
    fig, axs, rows, cols = _grid(n)
    for k in range(n):
        ax = axs[k]
        bottom_row = k // cols == rows - 1
        first_column = k % cols == 0
        if plot_type == 1:
            ax.plot(position[k][:, 0], position[k][:, 1])
            if bottom_row:
                ax.set_xlabel("x")
            if first_column:
                ax.set_ylabel("y")
        else:
            ax.plot(time[k], position[k])
            if k == n - 1:
                ax.legend(["x", "y"])
            if bottom_row:
                ax.set_xlabel("time (s)")
            if first_column:
                ax.set_ylabel("position")
    if show:
        plt.show()
    return fig


def plot_velocity(velocity: Sequence[ArrayLike], time: Sequence[ArrayLike], plot_type: int = 1, show: bool = True):
    """Plot the velocity of one or more movements, one panel each.

    Parameters
    ----------
    velocity : sequence of ndarray, shape (n_samples, 2)
        x/y velocity of each movement.
    time : sequence of ndarray, shape (n_samples,)
        Time base of each movement.
    plot_type : {1, 2}, default 1
        1 draws the x and y velocity against time; 2 draws the tangential
        speed against time.
    show : bool, default True
        Call ``matplotlib.pyplot.show()`` before returning.

    Returns
    -------
    matplotlib.figure.Figure
        The figure that was created.
    """
    if plot_type not in (1, 2):
        raise ValueError("Unknown plot type")

    n = len(velocity)
    fig, axs, rows, cols = _grid(n)
    for k in range(n):
        ax = axs[k]
        if plot_type == 1:
            ax.plot(time[k], velocity[k])
            if k == n - 1:
                ax.legend(["v_x", "v_y"])
        else:
            ax.plot(time[k], np.linalg.norm(velocity[k], axis=1))
        if k // cols == rows - 1:
            ax.set_xlabel("time")
        if k % cols == 0:
            ax.set_ylabel("velocity")
    if show:
        plt.show()
    return fig


def _plot_positions_against_time(ax: Axes, data: dict, axis: int, color: str):
    """Draw each submovement's position over its own duration; return the first line."""
    first = None
    for s in range(data["numSubmovements"]):
        active = (data["t"] >= data["t0"][s]) & (data["t"] <= data["t0"][s] + data["D"][s])
        (line,) = ax.plot(data["t"][active], data["pos"][s, active, axis], color)
        if first is None:
            first = line
    return first


def _plot_path(ax: Axes, data: dict):
    """Draw the x-y path of each submovement and of the whole movement."""
    first = None
    for s in range(data["numSubmovements"]):
        active = (data["t"] >= data["t0"][s]) & (data["t"] <= data["t0"][s] + data["D"][s])
        (line,) = ax.plot(data["pos"][s, active, 0], data["pos"][s, active, 1], "b")
        if first is None:
            first = line
    (total,) = ax.plot(data["sumPos"][:, 0], data["sumPos"][:, 1], "k--", linewidth=2)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if first is not None:
        ax.legend([first, total], ["Submovements", "Sum submovements"])


def plot_submovements_1d(parameters: ArrayLike, t: ArrayLike | None = None, plot_type: int = 1, x0: float = 0):
    """Plot a 1D decomposition on the current axes.

    Parameters
    ----------
    parameters : array_like
        ``[t0, D, A]`` per submovement.
    t : array_like, optional
        Time base; by default 100 points spanning the submovements.
    plot_type : {1, 2, 3, 4}, default 1
        1. Submovement velocities and their sum.
        2. Submovement velocities only.
        3. Submovement positions and the summed position.
        4. Submovement positions only.
    x0 : float, default 0
        Position before the first submovement.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on.
    """
    if plot_type not in (1, 2, 3, 4):
        raise ValueError("Unknown plot type")
    data = prepare_submovement_kinematics(parameters, 1, t, [x0])
    t = data["t"]
    ax = plt.gca()

    if plot_type in (1, 2):
        lines = ax.plot(t, data["vel"][:, :, 0].T, "b")
        ax.set_xlabel("time")
        ax.set_ylabel("velocity")
        if plot_type == 1:
            (total,) = ax.plot(t, np.sum(data["vel"][:, :, 0], axis=0), "k--", linewidth=2)
            ax.legend([lines[0], total], ["Submovements velocity", "Sum movements velocity"])
    else:
        first = _plot_positions_against_time(ax, data, 0, "b")
        ax.set_xlabel("time")
        ax.set_ylabel("position")
        if plot_type == 3:
            (total,) = ax.plot(t, data["sumPos"][:, 0], "k--", linewidth=2)
            ax.legend([first, total], ["Submovements x", "Sum submovements x"])
        else:
            ax.legend([first], ["Submovements x"])
    return ax


def plot_submovements_2d(
    parameters: ArrayLike, t: ArrayLike | None = None, plot_type: int = 1, x0: float = 0, y0: float = 0
):
    """Plot a 2D decomposition in a new figure.

    Parameters
    ----------
    parameters : array_like
        ``[t0, D, Ax, Ay]`` per submovement.
    t : array_like, optional
        Time base; by default 100 points spanning the submovements.
    plot_type : {1, 2, 3, 4, 5}, default 1
        1. x and y velocities side by side, with their sums.
        2. x and y velocities side by side, submovements only.
        3. x and y positions side by side, with the summed position.
        4. x and y positions side by side, submovements only.
        5. The x-y path.
    x0, y0 : float, default 0
        Position before the first submovement.

    Returns
    -------
    numpy.ndarray of Axes, or Axes
        The two axes for plot types 1 to 4, a single axes for type 5.
    """
    if plot_type not in (1, 2, 3, 4, 5):
        raise ValueError("Unknown plot type")
    data = prepare_submovement_kinematics(parameters, 2, t, [x0, y0])
    t = data["t"]

    if plot_type == 5:
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        _plot_path(ax, data)
        fig.tight_layout()
        return ax

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for axis, ax in enumerate(axs):
        name, color = _AXIS_NAMES[axis], _AXIS_COLORS[axis]
        ax.set_xlabel("time")
        if plot_type in (1, 2):
            lines = ax.plot(t, data["vel"][:, :, axis].T, color)
            ax.set_ylabel(f"velocity {name}")
            if plot_type == 1:
                (total,) = ax.plot(t, np.sum(data["vel"][:, :, axis], axis=0), "k--", linewidth=2)
                ax.legend([lines[0], total], [f"Submovements v_{name}", f"Sum movements v_{name}"])
        else:
            first = _plot_positions_against_time(ax, data, axis, color)
            ax.set_ylabel(f"position {name}")
            if plot_type == 3:
                (total,) = ax.plot(t, data["sumPos"][:, axis], "k--", linewidth=2)
                ax.legend([first, total], [f"Submovements {name}", f"Sum {name}"])
    fig.tight_layout()
    return axs


def plot_velocity_and_reconstruction_2d(
    velocity: ArrayLike, parameters: ArrayLike, t: ArrayLike | None = None, x0: float = 0, y0: float = 0
):
    """Plot measured and reconstructed 2D velocity side by side.

    Parameters
    ----------
    velocity : array_like, shape (n_samples, 2)
        Measured velocity.
    parameters : array_like
        ``[t0, D, Ax, Ay]`` per submovement.
    t : array_like, shape (n_samples,), optional
        Time base of ``velocity``.  If omitted, 100 points spanning the
        submovements are used and ``velocity`` must have 100 rows.
    x0, y0 : float, default 0
        Unused; kept for backward compatibility.

    Returns
    -------
    numpy.ndarray of Axes
        Left: x velocity; right: y velocity.

    Raises
    ------
    ValueError
        If ``velocity`` is not ``(n_samples, 2)`` or does not match ``t``.
    """
    velocity = np.asarray(velocity, dtype=float)
    if velocity.ndim != 2 or velocity.shape[1] != 2:
        raise ValueError("velocity must have shape (N, 2)")

    data = prepare_submovement_kinematics(parameters, 2, t, [x0, y0])
    t = data["t"]
    reconstructed = np.sum(data["vel"], axis=0)
    if velocity.shape[0] != t.shape[0]:
        raise ValueError("velocity and t must have matching lengths")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for axis, ax in enumerate(axs):
        name, color = _AXIS_NAMES[axis], _AXIS_COLORS[axis]
        ax.plot(t, velocity[:, axis], "k", label=f"Measured v_{name}")
        ax.plot(t, reconstructed[:, axis], f"{color}--", linewidth=2, label=f"Reconstructed v_{name}")
        ax.set_xlabel("time")
        ax.set_ylabel(f"velocity {name}")
        ax.legend()
    fig.tight_layout()
    return axs


def plot_submovements_3d(
    parameters: ArrayLike,
    t: ArrayLike | None = None,
    plot_type: int = 1,
    x0: float = 0,
    y0: float = 0,
    z0: float = 0,
):
    """Plot a 3D decomposition on the current axes.

    Parameters
    ----------
    parameters : array_like
        ``[t0, D, Ax, Ay, Az]`` per submovement.
    t : array_like, optional
        Time base; by default 100 points spanning the submovements.
    plot_type : {1, 2, 3, 4, 5}, default 1
        1. Velocities along x (blue), y (red) and z (green), with their sums.
        2. Velocities only.
        3. Positions along each axis, with the summed positions.
        4. Positions only.
        5. The x-y projection of the path.
    x0, y0, z0 : float, default 0
        Position before the first submovement.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on.
    """
    if plot_type not in (1, 2, 3, 4, 5):
        raise ValueError("Unknown plot type")
    data = prepare_submovement_kinematics(parameters, 3, t, [x0, y0, z0])
    t = data["t"]
    ax = plt.gca()

    if plot_type == 5:
        _plot_path(ax, data)
    elif plot_type in (1, 2):
        handles = [ax.plot(t, data["vel"][:, :, axis].T, _AXIS_COLORS[axis])[0] for axis in range(3)]
        labels = [f"Submovements v_{name}" for name in _AXIS_NAMES]
        ax.set_xlabel("time")
        ax.set_ylabel("velocity")
        if plot_type == 1:
            for axis in range(3):
                total = np.sum(data["vel"][:, :, axis], axis=0)
                handles.append(ax.plot(t, total, _SUM_STYLES[axis], linewidth=2)[0])
                labels.append(f"Sum v_{_AXIS_NAMES[axis]}")
            ax.legend(handles, labels)
    else:
        first = _plot_positions_against_time(ax, data, 0, "b")
        _plot_positions_against_time(ax, data, 1, "r")
        _plot_positions_against_time(ax, data, 2, "g")
        ax.set_xlabel("time")
        ax.set_ylabel("position")
        if plot_type == 3:
            totals = [ax.plot(t, data["sumPos"][:, axis], _SUM_STYLES[axis], linewidth=2)[0] for axis in range(3)]
            ax.legend([first, *totals], ["Submovements x", "Sum x", "Sum y", "Sum z"])
    return ax


def plot_decomposition(
    time: ArrayLike,
    velocity: ArrayLike,
    parameters: ArrayLike,
    axes: Sequence[Axes] | None = None,
):
    """Plot measured velocity, the fitted submovements and their sum.

    Works for 1D, 2D and 3D data: one panel per axis.

    Parameters
    ----------
    time : array_like, shape (n_samples,)
        Time base of the recording.
    velocity : array_like, shape (n_samples,) or (n_samples, d)
        Measured velocity.
    parameters : array_like
        ``[t0, D, A_1..A_d]`` per submovement, e.g. the second output of
        :func:`submov.decompose_2d`, or ``np.column_stack`` of the ``t0s``,
        ``Ds`` and amplitude entries of a windowed decomposition.
    axes : sequence of Axes, optional
        One axes per spatial dimension to draw on; a new figure is created
        by default.

    Returns
    -------
    numpy.ndarray of Axes
        One axes per spatial dimension.

    Examples
    --------
    >>> import numpy as np
    >>> from submov import decompose_2d, reconstruct_velocity
    >>> from submov.plotting import plot_decomposition
    >>> t = np.arange(0.0, 1.5, 0.005)
    >>> v = reconstruct_velocity([0.1, 0.5, 1.0, 0.5, 0.7, 0.6, -0.5, 0.8], t, 2)
    >>> _, parameters, _ = decompose_2d(t, v, num_submovements=2, seed=0)
    >>> axes = plot_decomposition(t, v, parameters)
    """
    time = np.asarray(time, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    if velocity.ndim == 1:
        velocity = velocity[:, None]
    dimensions = velocity.shape[1]
    if velocity.shape[0] != time.size:
        raise ValueError("velocity and time must have matching lengths")

    matrix = parameters_as_matrix(parameters, dimensions)
    components = submovement_velocities(matrix, time, dimensions)

    if axes is None:
        _, axes = plt.subplots(dimensions, 1, figsize=(9, 2.6 * dimensions), sharex=True, squeeze=False)
        axes = axes[:, 0]
    axes = np.atleast_1d(np.asarray(axes, dtype=object))
    if axes.size != dimensions:
        raise ValueError(f"axes must contain {dimensions} Axes")

    for axis, ax in enumerate(axes):
        ax.plot(time, velocity[:, axis], color="0.25", linewidth=2.5, label="Measured")
        for s in range(matrix.shape[0]):
            active = (time >= matrix[s, 0]) & (time <= matrix[s, 0] + matrix[s, 1])
            ax.plot(
                time[active],
                components[s, active, axis],
                color="tab:blue",
                linewidth=1,
                label="Submovements" if s == 0 else None,
            )
            ax.fill_between(time[active], components[s, active, axis], color="tab:blue", alpha=0.15, linewidth=0)
        ax.plot(
            time,
            components[:, :, axis].sum(axis=0),
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
            label="Reconstruction",
        )
        suffix = f" {_AXIS_NAMES[axis]}" if dimensions > 1 else ""
        ax.set_ylabel(f"velocity{suffix}")
    axes[0].legend(loc="best", frameon=False)
    axes[-1].set_xlabel("time (s)")
    return axes
