"""The cost function and its gradient."""

from __future__ import annotations

import numpy as np
import pytest

from submov import MinimumJerkObjective, reconstruct_velocity

T = np.arange(0.0, 2.0 + 0.0025, 0.005)


def random_problem(rng, dimensions, count, penalty_weight=0.0):
    """Random data and random (not fitted) parameters, some running past the end."""
    velocity = rng.normal(size=(T.size, dimensions)).cumsum(axis=0) * 0.05
    parameters = np.column_stack(
        [rng.uniform(0, 1.9, count), rng.uniform(0.167, 1.0, count), rng.uniform(-3, 3, (count, dimensions))]
    ).ravel()
    penalty = {"weight": penalty_weight, "t0Sigma": 0.05, "dSigma": 0.05}
    objective = MinimumJerkObjective(T, velocity[:, 0] if dimensions == 1 else velocity, penalty=penalty)
    return objective, parameters


def numerical_gradient(objective, parameters, step=1e-6):
    gradient = np.zeros_like(parameters)
    for i in range(parameters.size):
        up, down = parameters.copy(), parameters.copy()
        up[i] += step
        down[i] -= step
        gradient[i] = (objective(up) - objective(down)) / (2 * step)
    return gradient


class TestValue:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_single_submovement_at_truth_costs_nothing(self, dimensions):
        truth = np.array([0.3, 0.6, 1.0, 0.7, -0.4][: dimensions + 2])
        objective = MinimumJerkObjective(T, reconstruct_velocity(truth, T, dimensions))
        assert objective(truth) == pytest.approx(0.0, abs=1e-25)

    def test_1d_overlapping_submovements_at_truth_cost_nothing(self):
        truth = np.array([0.2, 0.6, 1.0, 0.5, 0.7, -0.8, 0.9, 0.5, 0.4])
        objective = MinimumJerkObjective(T, reconstruct_velocity(truth, T, 1))
        assert objective(truth) == pytest.approx(0.0, abs=1e-25)

    def test_2d_non_overlapping_or_collinear_submovements_cost_nothing(self):
        separate = np.array([0.1, 0.5, 1.0, 0.5, 0.8, 0.6, -0.7, 0.9])
        assert MinimumJerkObjective(T, reconstruct_velocity(separate, T, 2))(separate) == pytest.approx(0, abs=1e-25)
        collinear = np.array([0.1, 0.6, 1.0, 0.5, 0.4, 0.6, 2.0, 1.0])  # overlapping, same direction
        assert MinimumJerkObjective(T, reconstruct_velocity(collinear, T, 2))(collinear) == pytest.approx(0, abs=1e-25)

    def test_2d_overlapping_submovements_in_different_directions_do_not_cost_zero(self):
        """Documented property of the cost: summed speeds are compared with the measured speed."""
        truth = np.array([0.2, 0.6, 0.0, 1.0, 0.5, 0.6, 1.0, 0.0])  # 50 % overlap, 90 degrees apart
        objective = MinimumJerkObjective(T, reconstruct_velocity(truth, T, 2))
        assert objective(truth) == pytest.approx(1.28e-2, rel=0.02)

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_explaining_nothing_costs_one(self, dimensions, rng):
        velocity = rng.normal(size=(T.size, dimensions))
        objective = MinimumJerkObjective(T, velocity[:, 0] if dimensions == 1 else velocity)
        nothing = np.array([0.1, 0.5] + [0.0] * dimensions)
        assert objective(nothing) == pytest.approx(1.0)

    def test_matches_the_formula(self, rng):
        velocity = rng.normal(size=(T.size, 2))
        parameters = np.array([0.2, 0.6, 1.0, 0.5, 0.7, 0.5, -0.5, 0.8])
        predicted = reconstruct_velocity(parameters, T, 2)
        rows = parameters.reshape(2, 4)
        summed_speed = sum(reconstruct_velocity([r[0], r[1], np.hypot(r[2], r[3])], T, 1) for r in rows)
        speed = np.hypot(velocity[:, 0], velocity[:, 1])
        expected = (np.sum((predicted - velocity) ** 2) + np.sum((summed_speed - speed) ** 2)) / (
            np.sum(velocity**2) + np.sum(speed**2)
        )
        assert MinimumJerkObjective(T, velocity)(parameters) == pytest.approx(expected, rel=1e-12)

    def test_all_zero_data_is_not_normalised(self):
        objective = MinimumJerkObjective(T, np.zeros(T.size))
        parameters = np.array([0.2, 0.5, 1.0])
        predicted = reconstruct_velocity(parameters, T, 1)
        assert objective(parameters) == pytest.approx(np.sum(predicted**2), rel=1e-12)
        assert objective([0.2, 0.5, 0.0]) == 0.0

    def test_column_vector_is_treated_as_1d(self, rng):
        velocity = rng.normal(size=T.size)
        parameters = [0.2, 0.5, 1.0]
        assert MinimumJerkObjective(T, velocity[:, None])(parameters) == MinimumJerkObjective(T, velocity)(parameters)
        assert MinimumJerkObjective(T, velocity[:, None]).dimensions == 1

    def test_attributes(self):
        objective = MinimumJerkObjective(T, np.zeros((T.size, 3)))
        assert (objective.dimensions, objective.parameters_per_submovement) == (3, 5)


class TestExtensionPastTheLastSample:
    def test_fit_is_longer_and_cost_is_higher(self):
        inside = np.array([1.0, 0.8, 1.0])
        objective = MinimumJerkObjective(T, reconstruct_velocity(inside, T, 1))
        assert objective.reconstruct(inside).shape == T.shape

        late = np.array([1.5, 1.0, 1.0])  # ends at 2.5 s, data end at 2.0 s
        fit = objective.reconstruct(late)
        assert fit.size == T.size + 100
        on_data_only = np.sum((reconstruct_velocity(late, T, 1) - reconstruct_velocity(inside, T, 1)) ** 2)
        scale = np.sum(reconstruct_velocity(inside, T, 1) ** 2)
        assert objective(late) > on_data_only / scale

    def test_fit_on_extension_is_the_model(self):
        late = np.array([1.5, 1.0, 1.0, 0.5])
        objective = MinimumJerkObjective(T, np.zeros((T.size, 2)))
        fit = objective.reconstruct(late)
        extended_time = np.concatenate([T[:-1], T[-1] + 0.005 * np.arange(fit.shape[0] - T.size + 1)])
        np.testing.assert_allclose(fit, reconstruct_velocity(late, extended_time, 2), atol=1e-12)

    def test_results_do_not_depend_on_evaluation_history(self, rng):
        velocity = rng.normal(size=T.size)
        short, late, later = np.array([0.5, 0.5, 1.0]), np.array([1.9, 0.6, 1.0]), np.array([1.95, 1.0, -2.0])
        used = MinimumJerkObjective(T, velocity)
        history = [used(later), used(short), used(late), used(later), used(short)]
        fresh = [MinimumJerkObjective(T, velocity)(p) for p in (later, short, late, later, short)]
        assert history == fresh

    def test_single_sample(self):
        objective = MinimumJerkObjective([0.0], [1.0])
        value, gradient = objective.value_and_gradient([0.0, 0.5, 1.0])
        assert np.isfinite(value) and np.all(np.isfinite(gradient))


class TestGradient:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    @pytest.mark.parametrize("count", [1, 2, 4])
    @pytest.mark.parametrize("penalty_weight", [0.0, 0.5])
    def test_matches_central_differences(self, dimensions, count, penalty_weight):
        rng = np.random.default_rng(100 * dimensions + 10 * count + int(penalty_weight > 0))
        for _ in range(20):
            objective, parameters = random_problem(rng, dimensions, count, penalty_weight)
            value, gradient = objective.value_and_gradient(parameters)
            assert value == objective(parameters)
            numerical = numerical_gradient(objective, parameters)
            np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-6 * max(1.0, np.abs(numerical).max()))

    def test_gradient_is_zero_at_a_perfect_fit(self):
        truth = np.array([0.2, 0.6, 1.0, 0.9, 0.7, -0.8])
        objective = MinimumJerkObjective(T, reconstruct_velocity(truth, T, 1))
        _, gradient = objective.value_and_gradient(truth)
        np.testing.assert_allclose(gradient, 0.0, atol=1e-12)

    def test_zero_amplitude_vector_gives_finite_gradient(self, rng):
        velocity = rng.normal(size=(T.size, 2))
        value, gradient = MinimumJerkObjective(T, velocity).value_and_gradient([0.2, 0.5, 0.0, 0.0])
        assert np.isfinite(value) and np.all(np.isfinite(gradient))

    def test_gradient_has_one_entry_per_parameter(self, rng):
        objective, parameters = random_problem(rng, 3, 4)
        assert objective.value_and_gradient(parameters)[1].shape == parameters.shape


class TestPairCancellationPenalty:
    def test_matches_the_formula(self, rng):
        objective, parameters = random_problem(rng, 2, 3, penalty_weight=0.7)
        plain = MinimumJerkObjective(T, objective._traj[:, : T.size].T)
        rows = parameters.reshape(3, 4)
        expected = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                similarity = np.exp(
                    -(((rows[i, 0] - rows[j, 0]) / 0.05) ** 2) - ((rows[i, 1] - rows[j, 1]) / 0.05) ** 2
                )
                expected += 0.7 * similarity * np.sum((rows[i, 2:] - rows[j, 2:]) ** 2)
        assert objective(parameters) - plain(parameters) == pytest.approx(expected, rel=1e-9, abs=1e-12)

    def test_cancelling_pair_is_penalised_and_identical_pair_is_not(self):
        velocity = reconstruct_velocity([0.2, 0.6, 0.2], T, 1)
        penalised = MinimumJerkObjective(T, velocity, penalty={"weight": 1.0, "t0Sigma": 0.05, "dSigma": 0.05})
        plain = MinimumJerkObjective(T, velocity)
        cancelling = np.array([0.2, 0.6, 3.2, 0.2, 0.6, -3.0])  # sums to the data exactly
        assert plain(cancelling) == pytest.approx(0.0, abs=1e-20)
        assert penalised(cancelling) == pytest.approx(6.2**2, rel=1e-9)
        identical = np.array([0.2, 0.6, 0.1, 0.2, 0.6, 0.1])
        assert penalised(identical) == pytest.approx(plain(identical))

    def test_single_submovement_has_no_penalty(self, rng):
        objective, parameters = random_problem(rng, 1, 1, penalty_weight=5.0)
        plain = MinimumJerkObjective(T, objective._traj[0, : T.size])
        assert objective(parameters) == plain(parameters)

    def test_partial_settings_keep_the_other_defaults(self):
        objective = MinimumJerkObjective(T, np.zeros(T.size), penalty={"weight": 2.0})
        assert (objective._penalty_weight, objective._penalty_t0_sigma, objective._penalty_d_sigma) == (2.0, 0.05, 0.05)


class TestOutputs:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_reconstruct_matches_the_model(self, dimensions, rng):
        parameters = np.column_stack(
            [rng.uniform(0, 1.0, 3), rng.uniform(0.2, 0.9, 3), rng.uniform(-2, 2, (3, dimensions))]
        ).ravel()
        objective = MinimumJerkObjective(T, np.zeros(T.size) if dimensions == 1 else np.zeros((T.size, dimensions)))
        fit = objective.reconstruct(parameters)
        assert fit.shape == ((T.size,) if dimensions == 1 else (T.size, dimensions))
        np.testing.assert_allclose(fit, reconstruct_velocity(parameters, T, dimensions), atol=1e-12)

    def test_error_and_fit_agree_with_the_separate_calls(self, rng):
        objective, parameters = random_problem(rng, 2, 3)
        value, fit = objective.error_and_fit(parameters)
        assert value == objective(parameters)
        np.testing.assert_array_equal(fit, objective.reconstruct(parameters))

    def test_inputs_are_not_modified_or_aliased(self, rng):
        time = T.copy()
        velocity = rng.normal(size=(T.size, 2))
        original = velocity.copy()
        objective = MinimumJerkObjective(time, velocity)
        objective([1.9, 1.0, 1.0, 1.0])  # forces the internal arrays to grow
        velocity[:] = 0
        np.testing.assert_array_equal(time, T)
        assert objective([0.2, 0.5, 0.0, 0.0]) == pytest.approx(1.0)  # still using the original data
        assert not np.array_equal(original, velocity)


class TestValidation:
    @pytest.mark.parametrize(
        "time, velocity, message",
        [
            (np.zeros((3, 2)), np.zeros(3), "time must be 1D"),
            (np.array([]), np.array([]), "at least one sample"),
            (np.arange(3.0), np.zeros(4), "equal length"),
            (np.arange(3.0), np.zeros((3, 4)), "vel must have shape"),
            (np.arange(3.0), np.zeros((3, 2, 2)), "vel must have shape"),
            (np.array([0.0, 0.0, 0.1]), np.zeros(3), "must be increasing"),
            (np.array([0.2, 0.1, 0.0]), np.zeros(3), "must be increasing"),
        ],
    )
    def test_bad_data(self, time, velocity, message):
        with pytest.raises(ValueError, match=message):
            MinimumJerkObjective(time, velocity)

    def test_bad_timedelta(self):
        with pytest.raises(ValueError, match="must be increasing"):
            MinimumJerkObjective(T, np.zeros(T.size), timedelta=0.0)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_parameters(self, bad):
        objective = MinimumJerkObjective(T, np.zeros(T.size))
        with pytest.raises(ValueError, match="parameters must be finite"):
            objective([bad, 0.5, 1.0])

    def test_wrong_number_of_parameters(self):
        with pytest.raises(ValueError):
            MinimumJerkObjective(T, np.zeros((T.size, 2)))([0.1, 0.5, 1.0])

    def test_explicit_timedelta_controls_the_extension(self):
        objective = MinimumJerkObjective(T, np.zeros(T.size), timedelta=0.01)
        assert objective.reconstruct([1.5, 1.0, 1.0]).size == T.size + 50
