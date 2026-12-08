"""Single-window decomposition through the public API."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from synthetic import parameter_errors, random_movement

import submov
from submov import reconstruct_velocity

T = np.arange(0.0, 2.0 + 0.0025, 0.005)
DECOMPOSE = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
ERROR = {1: submov.calculate_error_mj_1d, 2: submov.calculate_error_mj_2d, 3: submov.calculate_error_mj_3d}
# One random start finds a single submovement about one time in three and two separate ones
# about one time in ten.  FEW is for tests that check structure only; ONE_SUB and TWO_SUB make
# the chance of missing the fit negligible (below 1e-8), so results repeat on every platform.
FEW = {"numRestarts": 3}
ONE_SUB = {"numRestarts": 120}
TWO_SUB = {"numRestarts": 200}

ONE = {1: [0.3, 0.6, 1.2], 2: [0.3, 0.6, 1.2, 0.7], 3: [0.3, 0.6, 1.2, 0.7, -0.9]}
# two submovements that do not overlap in time: the truth is the global optimum in every dimension
TWO = {
    1: [0.15, 0.5, 1.0, 1.0, 0.6, -0.7],
    2: [0.15, 0.5, 1.0, 0.8, 1.0, 0.6, -0.7, 0.5],
    3: [0.15, 0.5, 1.0, 0.8, 0.4, 1.0, 0.6, -0.7, 0.5, -1.1],
}


def movement(parameters, dimensions, time=T):
    return reconstruct_velocity(parameters, time, dimensions)


def cost_of_optimum_near(truth, time, velocity):
    """Cost reached by one bounded optimisation started at the true parameters (default bounds)."""
    count, width = truth.shape
    ranges = [(-5.0, 5.0), (0.1, 5.0), (-5.0, 5.0)][: width - 2] if width > 3 else [(-5.0, 5.0)]
    lower = np.tile([0.0, 0.167] + [r[0] for r in ranges], count)
    upper = np.tile([time[-1] - 0.167, 1.0] + [r[1] for r in ranges], count)
    lower[::width] = np.arange(count) * 0.167
    objective = submov.MinimumJerkObjective(time, velocity)
    result = minimize(
        objective.value_and_gradient,
        truth.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
    )
    return float(result.fun)


class TestRecovery:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_one_submovement_is_recovered_exactly(self, dimensions):
        truth = np.array(ONE[dimensions])
        error, parameters, fit = DECOMPOSE[dimensions](
            T, movement(truth, dimensions), num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        assert error < 1e-8
        np.testing.assert_allclose(parameters, truth, atol=1e-3)
        np.testing.assert_allclose(fit, movement(truth, dimensions), atol=1e-2)

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_two_separate_submovements_are_recovered(self, dimensions):
        truth = np.array(TWO[dimensions])
        error, parameters, _ = DECOMPOSE[dimensions](
            T, movement(truth, dimensions), num_submovements=2, fitting_constraints=TWO_SUB, seed=0
        )
        assert error < 1e-6
        np.testing.assert_allclose(parameters, truth, atol=5e-3)

    @pytest.mark.slow
    def test_overlapping_1d_submovements_are_recovered(self):
        """Three overlapping 1D submovements: one start in about 150 finds them, hence 1500 restarts."""
        truth = np.array([0.1, 0.6, 1.0, 0.4, 0.7, -0.8, 0.9, 0.5, 0.6])
        error, parameters, _ = submov.decompose_1d(
            T, movement(truth, 1), num_submovements=3, fitting_constraints={"numRestarts": 1500}, seed=0
        )
        assert error < 1e-6
        np.testing.assert_allclose(parameters, truth, atol=5e-3)

    @pytest.mark.parametrize("dt", [0.01, 1 / 60, 0.002])
    def test_other_sampling_rates(self, dt):
        time = np.arange(0.0, 1.5, dt)
        truth = np.array(ONE[2])
        _, parameters, _ = submov.decompose_2d(
            time, movement(truth, 2, time), num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        np.testing.assert_allclose(parameters, truth, atol=2e-3)

    def test_noisy_single_submovement(self, rng):
        truth = np.array(ONE[1])
        clean = movement(truth, 1)
        noisy = clean + rng.normal(0, 0.05 * clean.max(), clean.shape)
        error, parameters, _ = submov.decompose_1d(T, noisy, num_submovements=1, fitting_constraints=ONE_SUB, seed=0)
        np.testing.assert_allclose(parameters, truth, atol=0.03)
        assert 0.001 < error < 0.05

    @pytest.mark.slow
    @pytest.mark.parametrize("dimensions, count", [(1, 2), (2, 2), (2, 3), (3, 2)])
    def test_enough_restarts_find_an_optimum_as_good_as_the_one_next_to_the_truth(self, dimensions, count):
        """Statistical check of the multi-start search on random overlapping movements.

        The reference for each movement is a single optimisation started at the true parameters.
        The benchmark study measures 95-99 % for these cells with 150 restarts; 9 of 12 is required.
        """
        rng = np.random.default_rng(7 * dimensions + count)
        hits = 0
        for _ in range(12):
            t, v, truth = random_movement(rng, dimensions, count)
            reference = cost_of_optimum_near(truth, t, v)
            error, _, _ = DECOMPOSE[dimensions](
                t, v, num_submovements=count, fitting_constraints={"numRestarts": 150}, seed=rng
            )
            hits += error <= reference * 1.01 + 1e-6
        assert hits >= 9


class TestOutputs:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_single_count(self, dimensions):
        velocity = movement(TWO[dimensions], dimensions)
        error, parameters, fit = DECOMPOSE[dimensions](T, velocity, num_submovements=2, fitting_constraints=FEW, seed=0)
        assert isinstance(error, float)
        assert parameters.shape == (2 * (dimensions + 2),)
        assert fit.shape[1:] == velocity.shape[1:] and fit.shape[0] >= T.size
        onsets = parameters.reshape(2, -1)[:, 0]
        assert np.all(np.diff(onsets) >= 0)

    def test_fit_is_the_sum_of_the_returned_submovements(self):
        _, parameters, fit = submov.decompose_2d(
            T, movement(TWO[2], 2), num_submovements=2, fitting_constraints=FEW, seed=0
        )
        if fit.shape[0] == T.size:
            np.testing.assert_allclose(fit, reconstruct_velocity(parameters, T, 2), atol=1e-10)

    def test_several_counts_give_one_result_per_count(self):
        errors, parameters, fits = submov.decompose_1d(
            T, movement(TWO[1], 1), num_submovements=[1, 2, 3], fitting_constraints=FEW, seed=0
        )
        assert isinstance(errors, np.ndarray) and errors.shape == (3,)
        assert [p.size for p in parameters] == [3, 6, 9]
        assert len(fits) == 3

    def test_default_is_one_to_four(self):
        errors, parameters, _ = submov.decompose_1d(
            T, movement(ONE[1], 1), fitting_constraints={"numRestarts": 1}, seed=0
        )
        assert [p.size for p in parameters] == [3, 6, 9, 12]
        assert errors.shape == (4,)

    @pytest.mark.parametrize("container", [list, tuple, np.array])
    def test_single_element_sequence_behaves_like_an_int(self, container):
        as_int = submov.decompose_1d(T, movement(ONE[1], 1), num_submovements=1, fitting_constraints=FEW, seed=3)
        as_seq = submov.decompose_1d(
            T, movement(ONE[1], 1), num_submovements=container([1]), fitting_constraints=FEW, seed=3
        )
        assert as_int[0] == as_seq[0]
        np.testing.assert_array_equal(as_int[1], as_seq[1])

    def test_more_submovements_never_fit_much_worse(self):
        errors, _, _ = submov.decompose_1d(
            T, movement(TWO[1], 1), num_submovements=[1, 2], fitting_constraints=TWO_SUB, seed=0
        )
        assert errors[1] < errors[0]

    def test_count_that_cannot_fit_in_the_window_gives_nan(self):
        short = np.arange(0.0, 0.4, 0.005)  # latest onset 0.233 s; a third onset would need 0.334 s
        errors, parameters, fits = submov.decompose_1d(
            short, movement([0.05, 0.3, 1.0], 1, short), num_submovements=[1, 3], fitting_constraints=FEW, seed=0
        )
        assert np.isfinite(errors[0]) and np.isnan(errors[1])
        assert np.isnan(parameters[1]) and np.isnan(fits[1])

    def test_fit_is_longer_than_the_data_when_a_submovement_runs_past_the_end(self):
        # Data stop mid-movement; the best single submovement extends beyond the last sample.
        time = np.arange(0.0, 0.5, 0.005)
        _, parameters, fit = submov.decompose_1d(
            time, movement([0.1, 0.8, 1.0], 1, time), num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        assert parameters[0] + parameters[1] > time[-1]
        assert fit.size > time.size

    def test_inputs_are_not_modified(self):
        time, velocity = T.copy(), movement(ONE[2], 2)
        original = velocity.copy()
        constraints = {"numRestarts": 2, "pairCancellationPenaltyWeight": 0.1}
        submov.decompose_2d(time, velocity, num_submovements=1, fitting_constraints=constraints, seed=0)
        np.testing.assert_array_equal(time, T)
        np.testing.assert_array_equal(velocity, original)
        assert constraints == {"numRestarts": 2, "pairCancellationPenaltyWeight": 0.1}

    def test_lists_are_accepted(self):
        velocity = movement(ONE[1], 1)
        _, parameters, _ = submov.decompose_1d(
            T.tolist(), velocity.tolist(), num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        np.testing.assert_allclose(parameters, ONE[1], atol=1e-3)

    def test_column_vector_velocity_in_1d(self):
        velocity = movement(ONE[1], 1)
        a = submov.decompose_1d(T, velocity, num_submovements=1, fitting_constraints=FEW, seed=1)
        b = submov.decompose_1d(T, velocity[:, None], num_submovements=1, fitting_constraints=FEW, seed=1)
        np.testing.assert_array_equal(a[1], b[1])
        assert b[2].ndim == 1


class TestBoundsAndConstraints:
    def test_amplitude_range_is_respected(self):
        _, parameters, _ = submov.decompose_1d(
            T, movement(ONE[1], 1), num_submovements=1, a_rng=(-0.5, 0.5), fitting_constraints=ONE_SUB, seed=0
        )
        assert parameters[2] == pytest.approx(0.5)

    def test_duration_limits_are_respected(self):
        velocity = movement([0.3, 0.6, 1.2], 1)
        _, short, _ = submov.decompose_1d(T, velocity, 1, fitting_constraints={"maxDuration": 0.4, **ONE_SUB}, seed=0)
        _, long, _ = submov.decompose_1d(T, velocity, 1, fitting_constraints={"minDuration": 0.8, **ONE_SUB}, seed=0)
        assert short[1] == pytest.approx(0.4) and long[1] == pytest.approx(0.8)

    def test_default_y_range_only_allows_positive_y_amplitudes(self):
        """The default y_rng=(0.1, 5) cannot represent a movement towards negative y."""
        truth = np.array([0.3, 0.6, 1.0, -0.8])
        velocity = movement(truth, 2)
        error_default, default, _ = submov.decompose_2d(
            T, velocity, num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        assert default[3] == pytest.approx(0.1)
        assert error_default > 0.1
        error_open, opened, _ = submov.decompose_2d(
            T, velocity, num_submovements=1, y_rng=(-5.0, 5.0), fitting_constraints=ONE_SUB, seed=0
        )
        assert error_open < 1e-8
        np.testing.assert_allclose(opened, truth, atol=1e-3)

    def test_default_y_range_in_3d(self):
        truth = np.array([0.3, 0.6, 1.0, -0.8, 0.5])
        _, default, _ = submov.decompose_3d(
            T, movement(truth, 3), num_submovements=1, fitting_constraints=ONE_SUB, seed=0
        )
        assert default[3] == pytest.approx(0.1)
        _, opened, _ = submov.decompose_3d(
            T, movement(truth, 3), num_submovements=1, y_rng=(-5.0, 5.0), fitting_constraints=ONE_SUB, seed=0
        )
        np.testing.assert_allclose(opened, truth, atol=1e-3)

    def test_latest_onset_is_window_end_minus_spacing(self):
        late = movement([1.9, 0.5, 1.0], 1)  # starts 0.1 s before the end of a 2 s window
        _, parameters, _ = submov.decompose_1d(T, late, num_submovements=1, fitting_constraints=ONE_SUB, seed=0)
        assert parameters[0] <= 2.0 - 0.167 + 1e-9

    def test_number_of_restarts_changes_the_work_done(self, monkeypatch):
        calls = []
        import submov.engine as engine

        original = engine.minimize
        monkeypatch.setattr(engine, "minimize", lambda *a, **k: calls.append(1) or original(*a, **k))
        submov.decompose_1d(T, movement(ONE[1], 1), num_submovements=1, fitting_constraints={"numRestarts": 7}, seed=0)
        assert len(calls) == 7
        calls.clear()
        submov.decompose_1d(T, movement(ONE[1], 1), num_submovements=1, seed=0)
        assert len(calls) == 20

    def test_pair_cancellation_penalty_discourages_cancelling_pairs(self):
        small = movement([0.3, 0.6, 0.3], 1)
        penalty = {
            "pairCancellationPenaltyWeight": 1.0,
            "pairCancellationT0Sigma": 0.3,
            "pairCancellationDSigma": 0.3,
        }
        _, parameters, _ = submov.decompose_1d(
            T, small, num_submovements=2, fitting_constraints={**TWO_SUB, **penalty}, seed=0
        )
        amplitudes = parameters.reshape(2, 3)[:, 2]
        assert np.sum(np.abs(amplitudes)) < 0.5  # total "travel" stays near the true 0.3
        # a cancelling pair that explains the data exactly costs far more with the penalty than without
        cancelling = np.array([0.3, 0.6, 2.3, 0.3, 0.6, -2.0])
        plain, _ = submov.calculate_error_mj_1d(cancelling, T, small)
        penalised, _ = submov.calculate_error_mj_1d(
            cancelling, T, small, 0.005, {"weight": 1.0, "t0Sigma": 0.3, "dSigma": 0.3}
        )
        assert plain == pytest.approx(0.0, abs=1e-20) and penalised == pytest.approx(4.3**2)

    def test_criteria_is_ignored(self):
        a = submov.decompose_1d(T, movement(ONE[1], 1), 1, criteria=0.5, fitting_constraints=FEW, seed=4)
        b = submov.decompose_1d(T, movement(ONE[1], 1), 1, criteria=-np.inf, fitting_constraints=FEW, seed=4)
        np.testing.assert_array_equal(a[1], b[1])


class TestSeedsAndGradientModes:
    def test_int_seed_is_reproducible(self):
        velocity = movement(TWO[2], 2)
        a = submov.decompose_2d(T, velocity, num_submovements=2, fitting_constraints=FEW, seed=11)
        b = submov.decompose_2d(T, velocity, num_submovements=2, fitting_constraints=FEW, seed=11)
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])

    def test_global_numpy_seed_is_honoured_when_no_seed_is_given(self):
        velocity = movement(TWO[1], 1)
        np.random.seed(3)
        a = submov.decompose_1d(T, velocity, num_submovements=2, fitting_constraints=FEW)
        np.random.seed(3)
        b = submov.decompose_1d(T, velocity, num_submovements=2, fitting_constraints=FEW)
        np.testing.assert_array_equal(a[1], b[1])

    def test_generator_and_randomstate_are_accepted(self):
        velocity = movement(ONE[1], 1)
        for seed in (np.random.default_rng(0), np.random.RandomState(0)):
            _, parameters, _ = submov.decompose_1d(
                T, velocity, num_submovements=1, fitting_constraints=ONE_SUB, seed=seed
            )
            np.testing.assert_allclose(parameters, ONE[1], atol=1e-3)

    def test_a_single_start_can_miss_even_one_submovement(self):
        """Why restarts matter: a start whose bell does not touch the movement has a zero gradient."""
        velocity = movement([0.3, 0.3, 1.0], 1)
        errors = [
            submov.decompose_1d(T, velocity, 1, fitting_constraints={"numRestarts": 1}, seed=seed)[0]
            for seed in range(30)
        ]
        assert min(errors) < 1e-8
        assert max(errors) > 0.5

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_both_gradient_modes_agree_on_a_well_posed_problem(self, dimensions):
        velocity = movement(ONE[dimensions], dimensions)
        analytic = DECOMPOSE[dimensions](T, velocity, 1, fitting_constraints=ONE_SUB, seed=5, gradient="analytic")
        finite = DECOMPOSE[dimensions](
            T, velocity, 1, fitting_constraints=ONE_SUB, seed=5, gradient="finite-difference"
        )
        np.testing.assert_allclose(analytic[1], finite[1], atol=1e-4)

    def test_unknown_gradient_mode(self):
        with pytest.raises(ValueError, match="gradient must be one of"):
            submov.decompose_1d(T, movement(ONE[1], 1), 1, gradient="numeric")


class TestValidation:
    def test_time_must_be_1d(self):
        with pytest.raises(ValueError, match="time must be 1D"):
            submov.decompose_1d(np.zeros((5, 2)), np.zeros(5), 1)

    def test_time_must_not_be_empty(self):
        with pytest.raises(ValueError, match="at least one sample"):
            submov.decompose_1d([], [], 1)

    def test_lengths_must_match(self):
        with pytest.raises(ValueError, match="equal length"):
            submov.decompose_1d(T, np.zeros(T.size - 1), 1)

    def test_time_must_increase(self):
        with pytest.raises(ValueError, match="must be increasing"):
            submov.decompose_1d(np.zeros(10), np.zeros(10), 1)

    @pytest.mark.parametrize(
        "dimensions, shape, message",
        [
            (1, (T.size, 2), r"\(N,\) or \(N, 1\)"),
            (2, (T.size,), r"\(N, 2\)"),
            (2, (T.size, 3), r"\(N, 2\)"),
            (3, (T.size, 2), r"\(N, 3\)"),
        ],
    )
    def test_velocity_shape_must_match_the_function(self, dimensions, shape, message):
        with pytest.raises(ValueError, match=message):
            DECOMPOSE[dimensions](T, np.zeros(shape), 1)

    def test_unknown_constraint(self):
        with pytest.raises(ValueError, match="Unknown fitting constraint: restarts"):
            submov.decompose_1d(T, np.zeros(T.size), 1, fitting_constraints={"restarts": 3})

    def test_invalid_penalty(self):
        with pytest.raises(ValueError, match="pairCancellationPenaltyWeight"):
            submov.decompose_1d(T, np.zeros(T.size), 1, fitting_constraints={"pairCancellationPenaltyWeight": -1})

    def test_inverted_amplitude_range(self):
        with pytest.raises(ValueError, match="Lower bounds exceed upper bound"):
            submov.decompose_1d(T, np.zeros(T.size), 1, a_rng=(1.0, -1.0))


class TestCalculateError:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_returns_cost_and_fit(self, dimensions):
        truth = np.array(ONE[dimensions])
        velocity = movement(truth, dimensions)
        cost, fit = ERROR[dimensions](truth, T, velocity)
        assert cost == pytest.approx(0.0, abs=1e-20)
        np.testing.assert_allclose(fit, velocity, atol=1e-12)
        worse, _ = ERROR[dimensions](truth * 1.1, T, velocity)
        assert worse > 0.01

    def test_1d_accepts_a_column(self):
        velocity = movement(ONE[1], 1)
        assert submov.calculate_error_mj_1d(ONE[1], T, velocity[:, None])[0] == pytest.approx(0.0, abs=1e-20)

    def test_2d_needs_two_columns(self):
        with pytest.raises(ValueError, match=r"\(N, 2\)"):
            submov.calculate_error_mj_2d(ONE[2], T, np.zeros(T.size))

    def test_penalty_settings_are_used(self):
        pair = [0.2, 0.6, 2.0, 0.2, 0.6, -1.0]
        velocity = movement(pair, 1)
        plain, _ = submov.calculate_error_mj_1d(pair, T, velocity)
        penalised, _ = submov.calculate_error_mj_1d(
            pair, T, velocity, 0.005, {"weight": 1.0, "t0Sigma": 0.05, "dSigma": 0.05}
        )
        assert penalised - plain == pytest.approx(9.0)


def test_parameter_error_helper_is_order_independent():
    truth = np.array([[0.1, 0.5, 1.0], [0.8, 0.4, -1.0]])
    assert parameter_errors(truth[::-1].ravel(), truth) == (0.0, 0.0, 0.0)
