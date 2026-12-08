"""The minimum-jerk model: analytic properties that must hold for any parameters."""

from __future__ import annotations

import numpy as np
import pytest

import submov
from submov import min_jerk as mj

T = np.linspace(-0.5, 2.5, 6001)  # 0.5 ms grid, wider than every submovement below

CASES = [
    (0.0, 1.0, 1.0),
    (0.2, 0.5, 0.8),
    (0.7, 0.167, -2.5),
    (1.1, 1.0, 5.0),
    (0.05, 0.9, -0.01),
]


def integrate(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


@pytest.mark.parametrize("t0, duration, amplitude", CASES)
class TestSingleSubmovement:
    def test_velocity_integrates_to_amplitude(self, t0, duration, amplitude):
        v = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T)
        assert integrate(v, T) == pytest.approx(amplitude, rel=1e-5)

    def test_peak_velocity_is_1p875_amplitude_over_duration_at_midpoint(self, t0, duration, amplitude):
        middle = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, np.array([t0 + duration / 2]))
        assert middle[0] == pytest.approx(1.875 * amplitude / duration, rel=1e-12)
        v = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T)
        assert np.max(np.abs(v)) <= abs(middle[0]) * (1 + 1e-12)

    def test_velocity_is_zero_outside_the_submovement(self, t0, duration, amplitude):
        v = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T)
        outside = (t0 > T) | (t0 + duration < T)
        assert np.all(v[outside] == 0)
        inside = (t0 + 1e-6 < T) & (t0 + duration - 1e-6 > T)
        assert np.all(np.sign(v[inside]) == np.sign(amplitude))

    def test_velocity_is_symmetric_about_the_midpoint(self, t0, duration, amplitude):
        offsets = np.linspace(0, duration / 2, 50)
        before = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, t0 + duration / 2 - offsets)
        after = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, t0 + duration / 2 + offsets)
        np.testing.assert_allclose(before, after, rtol=1e-9, atol=1e-12)

    def test_position_goes_from_start_to_start_plus_amplitude(self, t0, duration, amplitude):
        x = mj.minimum_jerk_position_1d(t0, duration, amplitude, 0.3, T)
        assert np.all(x[t0 > T] == 0.3)
        assert np.all(x[t0 + duration < T] == 0.3 + amplitude)
        assert np.all(np.diff(x) * np.sign(amplitude) >= -1e-12)  # monotonic

    def test_velocity_is_the_derivative_of_position(self, t0, duration, amplitude):
        x = mj.minimum_jerk_position_1d(t0, duration, amplitude, 0.0, T)
        v = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T)
        scale = abs(amplitude) / duration
        np.testing.assert_allclose(np.gradient(x, T), v, atol=2e-3 * scale)

    def test_acceleration_is_the_derivative_of_velocity(self, t0, duration, amplitude):
        v = mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T)
        a = mj.minimum_jerk_acceleration_1d(t0, duration, amplitude, T)
        scale = abs(amplitude) / duration**2
        np.testing.assert_allclose(np.gradient(v, T), a, atol=5e-2 * scale)
        assert integrate(a, T) == pytest.approx(0.0, abs=1e-6 * scale)

    def test_jerk_is_the_derivative_of_acceleration(self, t0, duration, amplitude):
        a = mj.minimum_jerk_acceleration_1d(t0, duration, amplitude, T)
        j = mj.minimum_jerk_jerk_1d(t0, duration, amplitude, T)
        interior = (t0 + 0.02 * duration < T) & (t0 + 0.98 * duration > T)  # jerk jumps at both ends
        scale = abs(amplitude) / duration**3
        np.testing.assert_allclose(np.gradient(a, T)[interior], j[interior], atol=0.5 * scale)
        outside = (t0 > T) | (t0 + duration < T)
        assert np.all(j[outside] == 0) and np.all(a[outside] == 0)

    def test_amplitude_scales_linearly(self, t0, duration, amplitude):
        unit = mj.minimum_jerk_velocity_1d(t0, duration, 1.0, T)
        np.testing.assert_allclose(
            mj.minimum_jerk_velocity_1d(t0, duration, amplitude, T), amplitude * unit, atol=1e-12
        )


def test_basis_masks_partition_the_time_axis():
    nt, active, before, after, position_basis, velocity_basis = mj.minimum_jerk_basis(0.5, 0.4, T)
    assert np.all(active.astype(int) + before.astype(int) + after.astype(int) == 1)
    np.testing.assert_allclose(nt, (T - 0.5) / 0.4)
    assert position_basis[active].min() >= -1e-12 and position_basis[active].max() <= 1 + 1e-12
    assert velocity_basis[active].max() == pytest.approx(1.875, rel=1e-6)


def test_scalar_time_is_accepted():
    assert float(mj.minimum_jerk_velocity_1d(0.0, 1.0, 1.0, 0.5)) == pytest.approx(1.875)
    assert float(mj.minimum_jerk_position_1d(0.0, 1.0, 1.0, 0.0, 0.5)) == pytest.approx(0.5)


def test_2d_components_and_speed():
    vx, vy, speed = mj.minimum_jerk_velocity_2d(0.2, 0.6, 0.9, -1.2, T)
    np.testing.assert_array_equal(vx, mj.minimum_jerk_velocity_1d(0.2, 0.6, 0.9, T))
    np.testing.assert_array_equal(vy, mj.minimum_jerk_velocity_1d(0.2, 0.6, -1.2, T))
    np.testing.assert_allclose(speed, np.hypot(vx, vy), atol=1e-12)
    x, y = mj.minimum_jerk_position_2d(0.2, 0.6, 0.9, -1.2, 1.0, 2.0, T)
    assert (x[0], y[0], x[-1], y[-1]) == pytest.approx((1.0, 2.0, 1.9, 0.8))


def test_3d_components_and_speed():
    vx, vy, vz, speed = mj.minimum_jerk_velocity_3d(0.2, 0.6, 0.9, -1.2, 0.4, T)
    np.testing.assert_allclose(speed, np.sqrt(vx**2 + vy**2 + vz**2), atol=1e-12)
    x, y, z = mj.minimum_jerk_position_3d(0.2, 0.6, 0.9, -1.2, 0.4, 1.0, 2.0, 3.0, T)
    assert (x[-1], y[-1], z[-1]) == pytest.approx((1.9, 0.8, 3.4))


class TestParameterHelpers:
    def test_parameters_as_matrix_accepts_flat_and_2d(self):
        flat = [0.1, 0.5, 1.0, 2.0, 0.6, 0.4, -1.0, 0.5]
        matrix = submov.parameters_as_matrix(flat, 2)
        assert matrix.shape == (2, 4)
        np.testing.assert_array_equal(submov.parameters_as_matrix(matrix, 2), matrix)
        assert submov.parameters_as_matrix([], 3).shape == (0, 5)

    @pytest.mark.parametrize("dimensions, size", [(1, 4), (2, 6), (3, 7)])
    def test_parameters_as_matrix_rejects_wrong_length(self, dimensions, size):
        with pytest.raises(ValueError, match="multiple of"):
            submov.parameters_as_matrix(np.zeros(size), dimensions)

    @pytest.mark.parametrize("dimensions", [0, 4, -1])
    def test_parameters_as_matrix_rejects_bad_dimensions(self, dimensions):
        with pytest.raises(ValueError, match="dimensions must be 1, 2, or 3"):
            submov.parameters_as_matrix(np.zeros(6), dimensions)

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_velocities_shapes_and_sum(self, dimensions, rng):
        parameters = np.column_stack(
            [rng.uniform(0, 1, 4), rng.uniform(0.2, 1, 4), rng.uniform(-2, 2, (4, dimensions))]
        )
        t = np.linspace(0, 2, 201)
        each = submov.submovement_velocities(parameters, t, dimensions)
        assert each.shape == (4, 201, dimensions)
        total = submov.reconstruct_velocity(parameters.ravel(), t, dimensions)
        assert total.shape == ((201,) if dimensions == 1 else (201, dimensions))
        np.testing.assert_allclose(total.reshape(201, dimensions), each.sum(axis=0))

    def test_no_submovements_gives_zero_velocity(self):
        t = np.linspace(0, 1, 11)
        assert submov.submovement_velocities([], t, 2).shape == (0, 11, 2)
        np.testing.assert_array_equal(submov.reconstruct_velocity([], t, 2), np.zeros((11, 2)))
