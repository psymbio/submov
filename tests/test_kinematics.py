from __future__ import annotations

import numpy as np
import pytest

from submov import prepare_submovement_kinematics, reconstruct_velocity

PARAMETERS = {
    1: np.array([[0.8, 0.5, -0.4], [0.1, 0.6, 1.0], [0.5, 0.7, 0.3]]),  # deliberately unsorted
    2: np.array([[0.8, 0.5, -0.4, 0.2], [0.1, 0.6, 1.0, 0.5], [0.5, 0.7, 0.3, -0.6]]),
    3: np.array([[0.8, 0.5, -0.4, 0.2, 0.1], [0.1, 0.6, 1.0, 0.5, -0.3], [0.5, 0.7, 0.3, -0.6, 0.9]]),
}
T = np.linspace(0.0, 1.5, 3001)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
class TestKinematics:
    def test_shapes_and_sorting(self, dimensions):
        data = prepare_submovement_kinematics(PARAMETERS[dimensions].ravel(), dimensions, T)
        assert data["numSubmovements"] == 3
        np.testing.assert_array_equal(data["t0"], [0.1, 0.5, 0.8])
        np.testing.assert_array_equal(data["D"], [0.6, 0.7, 0.5])
        assert data["A"].shape == data["starts"].shape == (3, dimensions)
        assert data["vel"].shape == data["pos"].shape == (3, T.size, dimensions)
        assert data["sumPos"].shape == (T.size, dimensions)
        np.testing.assert_array_equal(data["t"], T)

    def test_each_submovement_starts_where_the_previous_amplitudes_end(self, dimensions):
        start = np.arange(1.0, dimensions + 1.0)
        data = prepare_submovement_kinematics(PARAMETERS[dimensions], dimensions, T, start)
        amplitudes = data["A"]
        np.testing.assert_allclose(data["starts"][0], start)
        np.testing.assert_allclose(data["starts"][1], start + amplitudes[0])
        np.testing.assert_allclose(data["starts"][2], start + amplitudes[0] + amplitudes[1])
        np.testing.assert_allclose(data["pos"][:, 0, :], data["starts"])
        np.testing.assert_allclose(data["pos"][:, -1, :], data["starts"] + amplitudes)

    def test_summed_position_is_the_integral_of_the_summed_velocity(self, dimensions):
        start = np.full(dimensions, 0.25)
        data = prepare_submovement_kinematics(PARAMETERS[dimensions], dimensions, T, start)
        np.testing.assert_allclose(data["sumPos"][0], start)
        np.testing.assert_allclose(data["sumPos"][-1], start + PARAMETERS[dimensions][:, 2:].sum(axis=0))
        velocity = data["vel"].sum(axis=0)
        np.testing.assert_allclose(
            velocity, reconstruct_velocity(PARAMETERS[dimensions], T, dimensions).reshape(-1, dimensions)
        )
        integral = start + np.concatenate(
            [np.zeros((1, dimensions)), np.cumsum((velocity[1:] + velocity[:-1]) / 2 * np.diff(T)[:, None], axis=0)]
        )
        np.testing.assert_allclose(data["sumPos"], integral, atol=1e-6)

    def test_default_time_base_spans_the_submovements(self, dimensions):
        data = prepare_submovement_kinematics(PARAMETERS[dimensions], dimensions)
        assert data["t"].size == 100
        assert data["t"][0] == pytest.approx(0.1) and data["t"][-1] == pytest.approx(1.3)

    def test_default_initial_position_is_the_origin(self, dimensions):
        data = prepare_submovement_kinematics(PARAMETERS[dimensions], dimensions, T)
        np.testing.assert_array_equal(data["starts"][0], np.zeros(dimensions))


def test_bad_dimensions():
    with pytest.raises(ValueError, match="dimensions must be 1, 2, or 3"):
        prepare_submovement_kinematics([0.1, 0.5, 1.0], 4)


def test_wrong_number_of_parameters():
    with pytest.raises(ValueError, match="multiple of 4"):
        prepare_submovement_kinematics([0.1, 0.5, 1.0], 2)


def test_wrong_number_of_initial_positions():
    with pytest.raises(ValueError):
        prepare_submovement_kinematics([0.1, 0.5, 1.0, 1.0], 2, T, [0.0])


def test_no_submovements_with_an_explicit_time_base():
    data = prepare_submovement_kinematics([], 2, T)
    assert data["numSubmovements"] == 0
    assert data["vel"].shape == (0, T.size, 2)
    np.testing.assert_array_equal(data["sumPos"], np.zeros((T.size, 2)))
