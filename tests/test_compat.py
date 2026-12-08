"""The historic ``movement_decompose_2d`` names."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.axes import Axes

import submov
from submov import compat, reconstruct_velocity

T = np.arange(0.0, 1.5, 0.005)


@pytest.fixture(autouse=True)
def _few_restarts(monkeypatch):
    """The legacy wrappers take no constraints argument; use enough restarts to be repeatable."""
    monkeypatch.setitem(submov.constraints.DEFAULT_FITTING_CONSTRAINTS, "numRestarts", 120)
    np.random.seed(0)


def test_same_names_as_the_old_module():
    assert sorted(compat.__all__) == sorted(
        [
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
    )
    for name in compat.__all__:
        assert callable(getattr(compat, name))


@pytest.mark.parametrize(
    "function, truth",
    [
        (compat.decompose_1D, [0.2, 0.6, 1.0]),
        (compat.decompose_2D, [0.2, 0.6, 1.0, 0.5]),
        (compat.decompose_3D, [0.2, 0.6, 1.0, 0.5, -0.7]),
    ],
)
def test_decompose_returns_error_and_one_row_per_submovement(function, truth):
    dimensions = len(truth) - 2
    error, parameters = function(T, reconstruct_velocity(truth, T, dimensions), n_sub_movement=1)
    assert error < 1e-8
    assert parameters.shape == (1, dimensions + 2)
    np.testing.assert_allclose(parameters[0], truth, atol=1e-3)


def test_default_is_four_submovements():
    _, parameters = compat.decompose_1D(T, reconstruct_velocity([0.2, 0.6, 1.0], T, 1))
    assert parameters.shape == (4, 3)


def test_amplitude_ranges_are_forwarded():
    velocity = reconstruct_velocity([0.2, 0.6, 1.0, -0.5], T, 2)
    _, parameters = compat.decompose_2D(T, velocity, n_sub_movement=1, x_rng=(-0.4, 0.4), y_rng=(-5.0, 5.0))
    assert parameters[0, 2] == pytest.approx(0.4)
    assert parameters[0, 3] < 0


def test_plot_aliases():
    p1, p2, p3 = [0.1, 0.5, 1.0], [0.1, 0.5, 1.0, 0.5], [0.1, 0.5, 1.0, 0.5, 0.2]
    assert isinstance(compat.plot_submovements_1D(p1, plot_type=3, x0=1.0), Axes)
    assert compat.plot_submovements_2D(p2, plot_type=1).shape == (2,)
    assert isinstance(compat.plot_submovements_2D(p2, plot_type=5, x0=1.0, y0=2.0), Axes)
    assert isinstance(compat.plot_submovements_3D(p3, plot_type=1, z0=1.0), Axes)
    t = np.linspace(0, 1, 50)
    assert compat.plot_velocity_and_reconstruction_2D(reconstruct_velocity(p2, t, 2), p2, t=t).shape == (2,)
