"""Plot helpers: every mode runs, draws what it says and returns its axes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from submov import plotting, reconstruct_velocity

P1 = np.array([0.1, 0.5, 1.0, 0.4, 0.6, -0.5, 0.9, 0.4, 0.7])
P2 = np.array([0.1, 0.5, 1.0, 0.5, 0.4, 0.6, -0.5, 0.8, 0.9, 0.4, 0.7, 0.2])
P3 = np.array([0.1, 0.5, 1.0, 0.5, 0.3, 0.4, 0.6, -0.5, 0.8, -0.2, 0.9, 0.4, 0.7, 0.2, 0.6])
T = np.linspace(0, 1.5, 151)


def trials(n=3):
    time = [np.linspace(0, 1, 50 + 10 * k) for k in range(n)]
    data = [np.column_stack([np.sin(t), np.cos(t)]) for t in time]
    return data, time


class TestTrajectoryGrids:
    @pytest.mark.parametrize("function", [plotting.plot_position, plotting.plot_velocity])
    @pytest.mark.parametrize("plot_type", [1, 2])
    @pytest.mark.parametrize("n", [1, 3, 5])
    def test_one_panel_per_movement(self, function, plot_type, n):
        data, time = trials(n)
        figure = function(data, time, plot_type=plot_type, show=False)
        assert isinstance(figure, Figure)
        visible = [ax for ax in figure.axes if ax.axison]
        assert len(visible) == n
        expected_lines = 1 if (function is plotting.plot_position) == (plot_type == 1) else 2
        assert all(len(ax.lines) == expected_lines for ax in visible)

    def test_tangential_speed_is_plotted(self):
        data, time = trials(1)
        figure = plotting.plot_velocity(data, time, plot_type=2, show=False)
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), 1.0)

    @pytest.mark.parametrize("function", [plotting.plot_position, plotting.plot_velocity])
    def test_unknown_plot_type(self, function):
        data, time = trials(1)
        with pytest.raises(ValueError, match="Unknown plot type"):
            function(data, time, plot_type=3)

    @pytest.mark.parametrize("function", [plotting.plot_position, plotting.plot_velocity])
    def test_show_is_called_by_default(self, function, monkeypatch):
        shown = []
        monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
        data, time = trials(1)
        function(data, time)
        assert shown == [True]
        function(data, time, show=False)
        assert shown == [True]


class TestSubmovements1D:
    @pytest.mark.parametrize("plot_type, lines", [(1, 4), (2, 3), (3, 4), (4, 3)])
    def test_modes(self, plot_type, lines):
        ax = plotting.plot_submovements_1d(P1, T, plot_type=plot_type)
        assert isinstance(ax, Axes) and ax is plt.gca()
        assert len(ax.lines) == lines
        assert ax.get_ylabel() == ("velocity" if plot_type < 3 else "position")

    def test_sum_line_is_the_reconstructed_velocity(self):
        ax = plotting.plot_submovements_1d(P1, T, plot_type=1)
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), reconstruct_velocity(P1, T, 1))

    def test_summed_position_ends_at_start_plus_total_amplitude(self):
        ax = plotting.plot_submovements_1d(P1, T, plot_type=3, x0=2.0)
        assert ax.lines[-1].get_ydata()[-1] == pytest.approx(2.0 + 1.0 - 0.5 + 0.7)

    def test_default_time_base_and_2d_parameter_array(self):
        ax = plotting.plot_submovements_1d(P1.reshape(3, 3))
        assert ax.lines[0].get_xdata().size == 100

    def test_unknown_plot_type(self):
        with pytest.raises(ValueError, match="Unknown plot type"):
            plotting.plot_submovements_1d(P1, T, plot_type=5)


class TestSubmovements2D:
    @pytest.mark.parametrize("plot_type, lines", [(1, 4), (2, 3), (3, 4), (4, 3)])
    def test_side_by_side_modes(self, plot_type, lines):
        axes = plotting.plot_submovements_2d(P2, T, plot_type=plot_type)
        assert axes.shape == (2,)
        assert [len(ax.lines) for ax in axes] == [lines, lines]
        quantity = "velocity" if plot_type < 3 else "position"
        assert [ax.get_ylabel() for ax in axes] == [f"{quantity} x", f"{quantity} y"]

    def test_path_mode(self):
        ax = plotting.plot_submovements_2d(P2, T, plot_type=5, x0=1.0, y0=-1.0)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 4
        path = ax.lines[-1]
        assert (path.get_xdata()[0], path.get_ydata()[0]) == pytest.approx((1.0, -1.0))
        assert (path.get_xdata()[-1], path.get_ydata()[-1]) == pytest.approx(
            (1.0 + 1.0 - 0.5 + 0.7, -1.0 + 0.5 + 0.8 + 0.2)
        )

    def test_unknown_plot_type(self):
        with pytest.raises(ValueError, match="Unknown plot type"):
            plotting.plot_submovements_2d(P2, T, plot_type=6)

    def test_wrong_parameter_length(self):
        with pytest.raises(ValueError, match="multiple of 4"):
            plotting.plot_submovements_2d(P1, T)


class TestSubmovements3D:
    @pytest.mark.parametrize("plot_type, lines", [(1, 12), (2, 9), (3, 12), (4, 9), (5, 4)])
    def test_modes(self, plot_type, lines):
        ax = plotting.plot_submovements_3d(P3, T, plot_type=plot_type)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == lines

    def test_unknown_plot_type(self):
        with pytest.raises(ValueError, match="Unknown plot type"):
            plotting.plot_submovements_3d(P3, T, plot_type=0)

    def test_path_of_an_empty_decomposition(self):
        ax = plotting.plot_submovements_3d([], T, plot_type=5)
        assert len(ax.lines) == 1 and ax.get_legend() is None


class TestVelocityAndReconstruction:
    def test_measured_and_reconstructed(self):
        velocity = reconstruct_velocity(P2, T, 2)
        axes = plotting.plot_velocity_and_reconstruction_2d(velocity, P2, T)
        assert axes.shape == (2,)
        for axis, ax in enumerate(axes):
            measured, reconstructed = ax.lines
            np.testing.assert_allclose(measured.get_ydata(), velocity[:, axis])
            np.testing.assert_allclose(reconstructed.get_ydata(), velocity[:, axis], atol=1e-12)
            assert ax.get_legend() is not None

    def test_velocity_must_be_n_by_2(self):
        with pytest.raises(ValueError, match=r"velocity must have shape \(N, 2\)"):
            plotting.plot_velocity_and_reconstruction_2d(np.zeros(T.size), P2, T)

    def test_velocity_must_match_time(self):
        with pytest.raises(ValueError, match="matching lengths"):
            plotting.plot_velocity_and_reconstruction_2d(np.zeros((10, 2)), P2, T)


class TestPlotDecomposition:
    @pytest.mark.parametrize("dimensions, parameters", [(1, P1), (2, P2), (3, P3)])
    def test_one_panel_per_axis(self, dimensions, parameters):
        velocity = reconstruct_velocity(parameters, T, dimensions)
        axes = plotting.plot_decomposition(T, velocity, parameters)
        assert len(axes) == dimensions
        for axis, ax in enumerate(axes):
            assert len(ax.lines) == 1 + 3 + 1  # measured, three submovements, reconstruction
            np.testing.assert_allclose(ax.lines[-1].get_ydata(), velocity.reshape(T.size, -1)[:, axis], atol=1e-12)
        assert axes[-1].get_xlabel() == "time (s)"

    def test_draws_on_given_axes(self):
        _, given = plt.subplots(2, 1)
        axes = plotting.plot_decomposition(T, reconstruct_velocity(P2, T, 2), P2, axes=given)
        assert axes[0] is given[0] and axes[1] is given[1]

    def test_single_given_axes_in_1d(self):
        _, ax = plt.subplots()
        axes = plotting.plot_decomposition(T, reconstruct_velocity(P1, T, 1), P1, axes=ax)
        assert axes[0] is ax

    def test_wrong_number_of_axes(self):
        _, given = plt.subplots(3, 1)
        with pytest.raises(ValueError, match="axes must contain 2"):
            plotting.plot_decomposition(T, np.zeros((T.size, 2)), P2, axes=given)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="matching lengths"):
            plotting.plot_decomposition(T, np.zeros(10), P1)

    def test_no_submovements(self):
        axes = plotting.plot_decomposition(T, np.zeros(T.size), [])
        assert len(axes[0].lines) == 2
