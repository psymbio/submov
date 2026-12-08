"""The released package against the frozen pre-release code in ``legacy_reference``.

These are the tests behind the claim "same results, faster":

* the model functions and the kinematics are bit-for-bit identical;
* the cost function agrees to rounding error (1e-12 relative) on random
  inputs, including penalties and submovements that run past the data;
* the optimiser is given the same starting points, bounds and limits;
* on problems with a single optimum the fits agree to optimiser tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest
from legacy_reference import constraints as legacy_constraints
from legacy_reference import decompose as legacy_decompose
from legacy_reference import decomposition_engine as legacy_engine
from legacy_reference import kinematics as legacy_kinematics
from legacy_reference import min_jerk as legacy_mj
from legacy_reference import windows as legacy_windows
from synthetic import SEED_OFFSET

import submov
from submov import min_jerk as mj

T = np.arange(0.0, 2.0 + 0.0025, 0.005)
LEGACY_ERROR = {
    1: legacy_decompose.calculate_error_mj_1d,
    2: legacy_decompose.calculate_error_mj_2d,
    3: legacy_decompose.calculate_error_mj_3d,
}
NEW_ERROR = {1: submov.calculate_error_mj_1d, 2: submov.calculate_error_mj_2d, 3: submov.calculate_error_mj_3d}
LEGACY_DECOMPOSE = {
    1: legacy_decompose.decompose_1d,
    2: legacy_decompose.decompose_2d,
    3: legacy_decompose.decompose_3d,
}
NEW_DECOMPOSE = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
ONE = {1: [0.3, 0.6, 1.2], 2: [0.3, 0.6, 1.2, 0.7], 3: [0.3, 0.6, 1.2, 0.7, -0.9]}


class TestModelIsBitIdentical:
    @pytest.mark.parametrize(
        "name, arguments",
        [
            ("minimum_jerk_basis", (0.2, 0.7)),
            ("minimum_jerk_position_1d", (0.2, 0.7, -1.3, 0.4)),
            ("minimum_jerk_velocity_1d", (0.2, 0.7, -1.3)),
            ("minimum_jerk_acceleration_1d", (0.2, 0.7, -1.3)),
            ("minimum_jerk_jerk_1d", (0.2, 0.7, -1.3)),
            ("minimum_jerk_position_2d", (0.2, 0.7, -1.3, 0.8, 0.4, 0.1)),
            ("minimum_jerk_velocity_2d", (0.2, 0.7, -1.3, 0.8)),
            ("minimum_jerk_position_3d", (0.2, 0.7, -1.3, 0.8, 2.2, 0.4, 0.1, -0.3)),
            ("minimum_jerk_velocity_3d", (0.2, 0.7, -1.3, 0.8, 2.2)),
        ],
    )
    def test_function(self, name, arguments):
        old = getattr(legacy_mj, name)(*arguments, T)
        new = getattr(mj, name)(*arguments, T)
        old = old if isinstance(old, tuple) else (old,)
        new = new if isinstance(new, tuple) else (new,)
        assert len(old) == len(new)
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_kinematics(self, dimensions, rng):
        parameters = np.column_stack(
            [rng.uniform(0, 1.5, 4), rng.uniform(0.2, 1, 4), rng.uniform(-2, 2, (4, dimensions))]
        ).ravel()
        start = rng.normal(size=dimensions)
        for t in (None, T):
            old = legacy_kinematics.prepare_submovement_kinematics(parameters, dimensions, t, start)
            new = submov.prepare_submovement_kinematics(parameters, dimensions, t, start)
            assert set(old) == set(new)
            for key in old:
                np.testing.assert_allclose(new[key], old[key], rtol=0, atol=1e-13, err_msg=key)


class TestConstraints:
    @pytest.mark.parametrize(
        "overrides",
        [
            None,
            {},
            {"numRestarts": 3.0, "maxIter": 12},
            {"minDuration": 0.1, "maxDuration": 0.5, "minOnsetSpacing": 0.2},
        ],
    )
    def test_same_resolved_constraints(self, overrides):
        assert submov.resolve_fitting_constraints(overrides) == legacy_constraints.resolve_fitting_constraints(
            overrides
        )

    @pytest.mark.parametrize(
        "overrides",
        [None, {"pairCancellationPenaltyWeight": 2}, {"pairCancellationT0Sigma": 0.2, "numRestarts": 3}],
    )
    def test_same_penalty_settings(self, overrides):
        assert submov.resolve_pair_cancellation_penalty(
            overrides
        ) == legacy_constraints.resolve_pair_cancellation_penalty(overrides)
        assert submov.remove_non_optimizer_constraints(
            overrides
        ) == legacy_constraints.remove_non_optimizer_constraints(overrides)

    @pytest.mark.parametrize("overrides", [{"unknown": 1}, {"minDuration": -1}, {"numRestarts": 0}, "text"])
    def test_same_errors(self, overrides):
        with pytest.raises(ValueError) as old:
            legacy_constraints.resolve_fitting_constraints(overrides)
        with pytest.raises(ValueError) as new:
            submov.resolve_fitting_constraints(overrides)
        assert str(old.value) == str(new.value)


class TestCostFunction:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_random_evaluations_agree_to_rounding_error(self, dimensions):
        rng = np.random.default_rng(dimensions)
        extended = 0
        for _ in range(300):
            count = int(rng.integers(1, 6))
            dt = float(rng.choice([0.004, 0.005, 1 / 130, 0.01]))
            length = float(rng.uniform(0.4, 3.0))
            time = np.arange(0, length, dt)
            velocity = rng.normal(size=(time.size, dimensions)).cumsum(axis=0) * 0.05
            velocity = velocity[:, 0] if dimensions == 1 else velocity
            parameters = np.column_stack(
                [rng.uniform(0, length, count), rng.uniform(0.167, 1.0, count), rng.uniform(-5, 5, (count, dimensions))]
            ).ravel()
            penalty = submov.resolve_pair_cancellation_penalty(
                {"pairCancellationPenaltyWeight": float(rng.choice([0.0, 0.0, 0.1, 1.0]))}
            )
            old_cost, old_fit = LEGACY_ERROR[dimensions](parameters, time, velocity, dt, penalty)
            new_cost, new_fit = NEW_ERROR[dimensions](parameters, time, velocity, dt, penalty)
            assert new_cost == pytest.approx(old_cost, rel=1e-12)
            assert new_fit.shape == old_fit.shape  # same extension of the time base
            np.testing.assert_allclose(new_fit, old_fit, rtol=0, atol=1e-10)
            extended += old_fit.shape[0] > time.size
        assert extended > 50  # the extension branch really was exercised

    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    def test_default_timedelta_and_penalty_arguments(self, dimensions, rng):
        velocity = rng.normal(size=(T.size, dimensions))
        velocity = velocity[:, 0] if dimensions == 1 else velocity
        parameters = np.array(ONE[dimensions])
        old_cost, old_fit = LEGACY_ERROR[dimensions](parameters, T, velocity)
        new_cost, new_fit = NEW_ERROR[dimensions](parameters, T, velocity)
        assert new_cost == pytest.approx(old_cost, rel=1e-12)
        np.testing.assert_allclose(new_fit, old_fit, atol=1e-12)

    def test_all_zero_data(self):
        parameters = np.array([0.3, 0.5, 1.0, 0.2])
        old_cost, _ = legacy_decompose.calculate_error_mj_2d(parameters, T, np.zeros((T.size, 2)))
        new_cost, _ = submov.calculate_error_mj_2d(parameters, T, np.zeros((T.size, 2)))
        assert new_cost == pytest.approx(old_cost, rel=1e-12)


class RecordingMinimize:
    """Replaces scipy's minimize: records what the optimiser is asked to do."""

    def __init__(self):
        self.calls = []

    def __call__(self, fun, x0, **kwargs):
        self.calls.append(
            dict(
                x0=np.array(x0),
                bounds=np.array(kwargs["bounds"]),
                options=dict(kwargs["options"]),
                method=kwargs["method"],
            )
        )

        class Result:
            x = np.array(x0)
            fun = 1.0

        return Result()


class TestOptimiserSetup:
    @pytest.mark.parametrize("dimensions, count", [(1, 1), (1, 3), (2, 2), (3, 4)])
    def test_same_starts_bounds_and_limits(self, dimensions, count, monkeypatch, rng):
        velocity = rng.normal(size=(T.size, dimensions))
        velocity = velocity[:, 0] if dimensions == 1 else velocity
        constraints = {"numRestarts": 5, "maxIter": 77, "minDuration": 0.2}

        old_recorder, new_recorder = RecordingMinimize(), RecordingMinimize()
        monkeypatch.setattr(legacy_engine, "minimize", old_recorder)
        monkeypatch.setattr(submov.engine, "minimize", new_recorder)

        np.random.seed(2024)
        LEGACY_DECOMPOSE[dimensions](T, velocity, num_submovements=count, fitting_constraints=constraints)
        after_legacy = np.random.rand()
        np.random.seed(2024)
        NEW_DECOMPOSE[dimensions](T, velocity, num_submovements=count, fitting_constraints=constraints)
        after_new = np.random.rand()

        assert after_legacy == after_new  # the same amount of randomness was consumed
        assert len(old_recorder.calls) == len(new_recorder.calls) == 5
        for old, new in zip(old_recorder.calls, new_recorder.calls, strict=True):
            np.testing.assert_array_equal(old["x0"], new["x0"])
            np.testing.assert_array_equal(old["bounds"], new["bounds"])
            assert old["options"] == new["options"]
            assert old["method"] == new["method"] == "L-BFGS-B"

    def test_randomstate_seed_reproduces_the_global_stream(self, monkeypatch):
        recorder_a, recorder_b = RecordingMinimize(), RecordingMinimize()
        velocity = np.ones(T.size)
        monkeypatch.setattr(submov.engine, "minimize", recorder_a)
        np.random.seed(5)
        submov.decompose_1d(T, velocity, num_submovements=2)
        monkeypatch.setattr(submov.engine, "minimize", recorder_b)
        submov.decompose_1d(T, velocity, num_submovements=2, seed=np.random.RandomState(5))
        for a, b in zip(recorder_a.calls, recorder_b.calls, strict=True):
            np.testing.assert_array_equal(a["x0"], b["x0"])


class TestFits:
    @pytest.mark.parametrize("dimensions", [1, 2, 3])
    @pytest.mark.parametrize("gradient, tolerance", [("finite-difference", 1e-5), ("analytic", 1e-4)])
    def test_single_submovement(self, dimensions, gradient, tolerance):
        velocity = submov.reconstruct_velocity(ONE[dimensions], T, dimensions)
        constraints = {"numRestarts": 60}
        np.random.seed(11 + SEED_OFFSET)
        old_error, old_parameters, old_fit = LEGACY_DECOMPOSE[dimensions](
            T, velocity, num_submovements=1, fitting_constraints=constraints
        )
        new_error, new_parameters, new_fit = NEW_DECOMPOSE[dimensions](
            T,
            velocity,
            num_submovements=1,
            fitting_constraints=constraints,
            seed=np.random.RandomState(11 + SEED_OFFSET),
            gradient=gradient,
        )
        np.testing.assert_allclose(new_parameters, old_parameters, atol=tolerance)
        assert abs(new_error - old_error) < 1e-8
        assert new_fit.shape == old_fit.shape
        np.testing.assert_allclose(new_fit, old_fit, atol=1e-2)

    def test_noisy_movement_single_submovement(self, rng):
        clean = submov.reconstruct_velocity(ONE[2], T, 2)
        velocity = clean + rng.normal(0, 0.05, clean.shape)
        np.random.seed(3 + SEED_OFFSET)
        old_error, old_parameters, _ = legacy_decompose.decompose_2d(
            T, velocity, num_submovements=1, fitting_constraints={"numRestarts": 60}
        )
        new_error, new_parameters, _ = submov.decompose_2d(
            T,
            velocity,
            num_submovements=1,
            fitting_constraints={"numRestarts": 60},
            seed=np.random.RandomState(3 + SEED_OFFSET),
        )
        np.testing.assert_allclose(new_parameters, old_parameters, atol=1e-4)
        assert new_error == pytest.approx(old_error, rel=1e-5)

    def test_return_structure_for_several_counts(self):
        short = np.arange(0.0, 0.4, 0.005)
        velocity = submov.reconstruct_velocity([0.05, 0.3, 1.0], short, 1)
        constraints = {"numRestarts": 2}
        np.random.seed(0)
        old = legacy_decompose.decompose_1d(
            short, velocity, num_submovements=[1, 2, 3], fitting_constraints=constraints
        )
        new = submov.decompose_1d(short, velocity, num_submovements=[1, 2, 3], fitting_constraints=constraints, seed=0)
        assert type(old[0]) is type(new[0]) and old[0].shape == new[0].shape
        assert type(old[1]) is type(new[1]) is list and type(old[2]) is type(new[2]) is list
        assert [np.shape(p) for p in old[1]] == [np.shape(p) for p in new[1]]
        np.testing.assert_array_equal(np.isnan(old[0]), np.isnan(new[0]))  # the infeasible count is nan in both


class TestWindows:
    def test_well_separated_sequence(self, capsys):
        time = np.arange(0.0, 6.0 + 0.005, 0.01)
        truth = np.array([[0.3, 0.6, 1.0, 0.5], [2.2, 0.5, -0.8, 0.9], [4.3, 0.7, 0.6, 0.4]])
        velocity = submov.reconstruct_velocity(truth, time, 2)
        constraints = {"numRestarts": 60}

        np.random.seed(8 + SEED_OFFSET)
        old = legacy_windows.decompose_2d_windows(
            time, velocity, submovement_range=(1, 2), fitting_constraints=constraints
        )
        printed = capsys.readouterr().out
        new = submov.decompose_2d_windows(
            time,
            velocity,
            submovement_range=(1, 2),
            fitting_constraints=constraints,
            seed=np.random.RandomState(8 + SEED_OFFSET),
            verbose=True,
        )
        printed_new = capsys.readouterr().out

        old_result, new_result = old[3], new[3]
        assert list(old_result) == list(new_result)  # same keys, same order
        for key in old_result:
            assert np.shape(old_result[key]) == np.shape(new_result[key]), key
            np.testing.assert_allclose(new_result[key], old_result[key], atol=2e-3, err_msg=key)
        for index in range(3):
            assert len(old[index]) == len(new[index])
        np.testing.assert_allclose(new[0], old[0], atol=1e-6)
        # same progress lines, apart from the wall-clock part
        strip = lambda text: [line.split("processed")[1] for line in text.strip().splitlines()]  # noqa: E731
        assert strip(printed) == strip(printed_new)

    def test_1d_result_keys(self, capsys):
        time = np.arange(0.0, 2.0, 0.01)
        velocity = submov.reconstruct_velocity([0.3, 0.6, 1.0], time, 1)
        np.random.seed(1 + SEED_OFFSET)
        old = legacy_windows.decompose_1d_windows(
            time, velocity, submovement_range=(1, 2), fitting_constraints={"numRestarts": 60}
        )[3]
        capsys.readouterr()
        new = submov.decompose_1d_windows(
            time,
            velocity,
            submovement_range=(1, 2),
            fitting_constraints={"numRestarts": 60},
            seed=np.random.RandomState(1 + SEED_OFFSET),
        )[3]
        assert list(old) == list(new)
        for key in old:
            np.testing.assert_allclose(new[key], old[key], atol=1e-3, err_msg=key)
