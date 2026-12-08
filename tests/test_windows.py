"""Sliding-window decomposition of long recordings."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from synthetic import match_submovements

import submov
from submov import reconstruct_velocity
from submov.windows import _choose_submovement_index

DT = 0.01
T = np.arange(0.0, 6.0 + DT / 2, DT)
# three well separated submovements: one per 2 s
TRUTH_1D = np.array([[0.3, 0.6, 1.0], [2.2, 0.5, -0.8], [4.3, 0.7, 0.6]])
TRUTH_2D = np.array([[0.3, 0.6, 1.0, 0.5], [2.2, 0.5, -0.8, 0.9], [4.3, 0.7, 0.6, 0.4]])
TRUTH_3D = np.array([[0.3, 0.6, 1.0, 0.5, -0.4], [2.2, 0.5, -0.8, 0.9, 0.7], [4.3, 0.7, 0.6, 0.4, 0.3]])
# A single random start finds one submovement in a 3 s window about one time in five, and two
# separate ones about one time in ten, so the number of restarts decides whether a test is
# repeatable.  FAST is for tests that check structure only; RELIABLE for tests that check
# which submovements are found (the chance of missing a pair in 200 starts is below 1e-8).
FAST = {"numRestarts": 8}
RELIABLE = {"numRestarts": 200}


def table(result, dimensions):
    keys = {1: ["As"], 2: ["Axs", "Ays"], 3: ["Axs", "Ays", "Azs"]}[dimensions]
    estimate = np.column_stack([result["t0s"], result["Ds"], *[result[k] for k in keys]])
    return estimate[np.argsort(estimate[:, 0])]


def moving(result, dimensions):
    """The reported submovements without zero-amplitude fillers, sorted by onset."""
    estimate = table(result, dimensions)
    return estimate[np.linalg.norm(estimate[:, 2:], axis=1) > 1e-6]


class TestChoosingTheCount:
    def test_first_count_below_criteria_wins(self):
        assert _choose_submovement_index([0.3, 0.2, 0.01], 0.25) == 1

    def test_otherwise_first_at_or_below_5_percent(self):
        assert _choose_submovement_index([0.3, 0.05, 0.01], -np.inf) == 1

    def test_otherwise_first_below_10_percent(self):
        assert _choose_submovement_index([0.3, 0.1, 0.09, 0.07], -np.inf) == 2

    def test_otherwise_the_smallest_cost(self):
        assert _choose_submovement_index([0.5, 0.2, 0.3], -np.inf) == 1

    def test_nan_costs_are_skipped(self):
        assert _choose_submovement_index([np.nan, 0.5, 0.2], -np.inf) == 2
        assert _choose_submovement_index([0.02, np.nan], -np.inf) == 0

    def test_single_cost(self):
        assert _choose_submovement_index(0.7, -np.inf) == 0

    def test_no_count_could_be_fitted(self):
        assert _choose_submovement_index([np.nan, np.nan], -np.inf) is None
        assert _choose_submovement_index(np.nan, 0.5) is None


class TestRecovery:
    def test_1d(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        errors, parameters, velocities, result = submov.decompose_1d_windows(
            T, velocity, fitting_constraints=RELIABLE, seed=0
        )
        np.testing.assert_allclose(moving(result, 1), TRUTH_1D, atol=5e-3)
        np.testing.assert_allclose(result["reconstructedVelocity"], velocity, atol=2e-2)
        assert len(errors) == len(parameters) == len(velocities) == len(result["startwindows"])

    def test_2d(self):
        velocity = reconstruct_velocity(TRUTH_2D, T, 2)
        _, _, _, result = submov.decompose_2d_windows(
            T, velocity, submovement_range=(1, 2), fitting_constraints=RELIABLE, seed=0
        )
        np.testing.assert_allclose(moving(result, 2), TRUTH_2D, atol=5e-3)

    def test_3d(self):
        velocity = reconstruct_velocity(TRUTH_3D, T, 3)
        _, _, _, result = submov.decompose_3d_windows(
            T, velocity, submovement_range=(1, 2), fitting_constraints=RELIABLE, seed=0
        )
        np.testing.assert_allclose(moving(result, 3), TRUTH_3D, atol=5e-3)

    def test_time_base_does_not_have_to_start_at_zero(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        _, _, _, result = submov.decompose_1d_windows(
            T + 100.0, velocity, submovement_range=(1, 2), fitting_constraints=RELIABLE, seed=0
        )
        shifted = TRUTH_1D + [100.0, 0.0, 0.0]
        np.testing.assert_allclose(moving(result, 1), shifted, atol=5e-3)
        assert result["startwindows"][0] == 100.0

    def test_submovement_straddling_a_window_boundary_is_found_once(self):
        truth = np.array([[0.5, 0.6, 1.0], [2.3, 0.8, -1.0], [4.6, 0.6, 0.7]])  # second one ends at 3.1 s
        velocity = reconstruct_velocity(truth, T, 1)
        _, _, _, result = submov.decompose_1d_windows(T, velocity, fitting_constraints=RELIABLE, seed=0)
        np.testing.assert_allclose(moving(result, 1), truth, atol=0.03)
        # the first window was cut short at the onset of the unfinished submovement ...
        assert result["endwindows"][0] == pytest.approx(2.3, abs=0.02)
        # ... and every window starts where the previous one ended
        np.testing.assert_allclose(result["startwindows"][1:], result["endwindows"][:-1])

    def test_known_limitation_late_crossing_submovement_is_biased(self):
        """Characterises a weakness of the windowing, so a future fix shows up as a deliberate change.

        A submovement that starts shortly before a window ends is first seen truncated; its onset is
        estimated late, the next window starts at that late onset and the refit misses the rise.
        """
        truth = np.array([[0.5, 0.6, 1.0], [2.7, 0.8, -1.0], [4.6, 0.6, 0.7]])  # crosses the 3 s boundary
        velocity = reconstruct_velocity(truth, T, 1)
        _, _, _, result = submov.decompose_1d_windows(T, velocity, fitting_constraints=RELIABLE, seed=0)
        estimate = moving(result, 1)
        crossing = estimate[np.argmin(np.abs(estimate[:, 0] - 2.7))]
        assert 0.05 < crossing[0] - 2.7 < 0.15  # onset about 90 ms late
        assert 0.10 < 0.8 - crossing[1] < 0.20  # about 140 ms too short
        assert 0.05 < 1.0 + crossing[2] < 0.20  # about 11 % too small
        # the other two are unaffected
        np.testing.assert_allclose(estimate[0], truth[0], atol=5e-3)
        np.testing.assert_allclose(estimate[np.argmin(np.abs(estimate[:, 0] - 4.6))], truth[2], atol=5e-3)

    def test_overlapping_train_is_mostly_recovered(self):
        truth = np.array(
            [
                [0.2, 0.6, 1.0],
                [0.7, 0.5, 0.6],
                [1.6, 0.7, -1.2],
                [2.5, 0.6, 0.8],
                [3.4, 0.8, -0.5],
                [4.4, 0.5, 0.9],
                [5.0, 0.6, -0.7],
            ]
        )
        velocity = reconstruct_velocity(truth, T, 1)
        _, _, _, result = submov.decompose_1d_windows(T, velocity, fitting_constraints={"numRestarts": 100}, seed=0)
        _, recall, precision = match_submovements(table(result, 1), truth)
        assert recall >= 5 / 7 and precision >= 5 / 7
        residual = result["reconstructedVelocity"] - velocity
        assert np.sum(residual**2) / np.sum(velocity**2) < 0.05


class TestOutputs:
    @pytest.mark.parametrize("dimensions, truth", [(1, TRUTH_1D), (2, TRUTH_2D), (3, TRUTH_3D)])
    def test_keys_and_shapes(self, dimensions, truth):
        velocity = reconstruct_velocity(truth, T, dimensions)
        function = {1: submov.decompose_1d_windows, 2: submov.decompose_2d_windows, 3: submov.decompose_3d_windows}
        errors, parameters, velocities, result = function[dimensions](T, velocity, fitting_constraints=FAST, seed=0)

        common = {
            "t0s",
            "Ds",
            "endtimes",
            "time",
            "vel",
            "startwindows",
            "endwindows",
            "submovementsVelocity",
            "reconstructedVelocity",
        }
        extra = {1: {"As", "parameters"}, 2: {"Axs", "Ays"}, 3: {"Axs", "Ays", "Azs"}}[dimensions]
        assert set(result) == common | extra

        n = result["t0s"].size
        assert n >= 1
        for key in ("Ds", "endtimes", *sorted(extra - {"parameters"})):
            assert result[key].shape == (n,)
        np.testing.assert_allclose(result["endtimes"], result["t0s"] + result["Ds"])
        np.testing.assert_array_equal(result["time"], T)
        np.testing.assert_array_equal(result["vel"], velocity)
        if dimensions == 1:
            assert result["submovementsVelocity"].shape == (T.size, n)
            assert result["reconstructedVelocity"].shape == (T.size,)
            assert result["parameters"].shape == (3 * n,)
            np.testing.assert_array_equal(result["parameters"].reshape(n, 3)[:, 2], result["As"])
            np.testing.assert_allclose(result["submovementsVelocity"].sum(axis=1), result["reconstructedVelocity"])
        else:
            assert result["submovementsVelocity"].shape == (T.size, n, dimensions)
            assert result["reconstructedVelocity"].shape == (T.size, dimensions)

        windows = len(result["startwindows"])
        assert len(errors) == len(parameters) == len(velocities) == windows == len(result["endwindows"])
        assert sum(p.size for p in parameters) == n * (dimensions + 2)
        for window_velocity in velocities:
            assert window_velocity.ndim == 2 and window_velocity.shape[1] == dimensions

    def test_reconstruction_is_the_sum_of_the_reported_submovements(self):
        velocity = reconstruct_velocity(TRUTH_2D, T, 2)
        _, _, _, result = submov.decompose_2d_windows(T, velocity, fitting_constraints=FAST, seed=0)
        rebuilt = reconstruct_velocity(table(result, 2), T, 2)
        np.testing.assert_allclose(result["reconstructedVelocity"], rebuilt, atol=1e-12)

    def test_single_candidate_count(self):
        """A one-element submovement_range crashed (NumPy 2) or found nothing (NumPy 1) before 0.1."""
        velocity = reconstruct_velocity(TRUTH_1D[:1], T[:201], 1)
        _, _, _, result = submov.decompose_1d_windows(
            T[:201], velocity, submovement_range=(1,), fitting_constraints=RELIABLE, seed=0
        )
        np.testing.assert_allclose(moving(result, 1), TRUTH_1D[:1], atol=5e-3)

    def test_window_longer_than_the_recording(self):
        velocity = reconstruct_velocity(TRUTH_1D[:1], T[:201], 1)
        errors, _, _, result = submov.decompose_1d_windows(T[:201], velocity, window_size=10.0, seed=0)
        assert len(errors) == 1
        assert result["endwindows"][-1] == pytest.approx(2.0)

    def test_window_too_short_for_every_candidate_count_is_skipped(self):
        """Counts of 2 or 3 need at least 0.334 s; the old code crashed on the 0.24 s left at the end."""
        time = np.arange(0.0, 3.245, DT)
        truth = np.array([[0.3, 0.6, 1.0], [1.4, 0.6, -1.0]])
        velocity = reconstruct_velocity(truth, time, 1)
        errors, parameters, _, result = submov.decompose_1d_windows(
            time, velocity, submovement_range=(2, 3), fitting_constraints=RELIABLE, seed=0
        )
        np.testing.assert_allclose(moving(result, 1), truth, atol=5e-3)
        assert np.isnan(errors[-1]) and parameters[-1].size == 0

    def test_still_running_submovement_is_subtracted_from_the_next_window(self):
        # the second submovement starts while the first is running and ends after the 3 s boundary
        truth = np.array([[1.3, 1.0, 1.0], [2.1, 1.0, -0.8]])
        time = T[:451]
        velocity = reconstruct_velocity(truth, time, 1)
        _, _, _, result = submov.decompose_1d_windows(time, velocity, fitting_constraints=RELIABLE, seed=0)
        # the second window starts at the onset of the unfinished submovement, inside the first one ...
        assert result["startwindows"][1] == pytest.approx(2.1, abs=0.02)
        # ... which is not fitted a second time
        np.testing.assert_allclose(moving(result, 1), truth, atol=0.03)

    def test_single_sample_recording(self):
        errors, parameters, velocities, result = submov.decompose_1d_windows([0.0], [1.0], seed=0)
        assert errors == [] and parameters == [] and velocities == []
        assert result["t0s"].size == 0 and result["parameters"].size == 0
        np.testing.assert_array_equal(result["reconstructedVelocity"], [0.0])

    def test_decomposition_stops_at_a_gap_longer_than_the_window(self):
        """Known limitation: the time base is assumed to be continuous."""
        truth = np.array([[0.3, 0.6, 1.0], [10.3, 0.6, 1.0]])
        time = np.concatenate([np.arange(0.0, 2.0, DT), np.arange(10.0, 12.0, DT)])
        velocity = reconstruct_velocity(truth, time, 1)
        _, _, _, result = submov.decompose_1d_windows(
            time, velocity, submovement_range=(1, 2), fitting_constraints=RELIABLE, seed=0
        )
        assert np.all(result["t0s"] < 5.0)  # the second block is never analysed
        np.testing.assert_allclose(moving(result, 1)[0], truth[0], atol=5e-3)

    def test_window_size_sets_the_number_of_windows(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        _, _, _, result = submov.decompose_1d_windows(
            T, velocity, submovement_range=(1, 2), window_size=2.0, fitting_constraints=RELIABLE, seed=0
        )
        assert len(result["startwindows"]) == 3
        np.testing.assert_allclose(moving(result, 1), TRUTH_1D, atol=1e-2)

    def test_still_recording_reconstructs_to_zero(self):
        _, _, _, result = submov.decompose_1d_windows(T[:301], np.zeros(301), fitting_constraints=FAST, seed=0)
        np.testing.assert_allclose(result["reconstructedVelocity"], 0.0, atol=1e-6)
        _, _, _, result = submov.decompose_2d_windows(
            T[:301], np.zeros((301, 2)), y_rng=(-5.0, 5.0), fitting_constraints=FAST, seed=0
        )
        np.testing.assert_allclose(result["reconstructedVelocity"], 0.0, atol=1e-6)

    def test_default_y_range_never_reports_a_smaller_y_amplitude(self):
        """Known limitation: y_rng=(0.1, 5) forces every reported submovement to move at least 0.1 in y."""
        for seed in range(4):
            _, _, _, result = submov.decompose_2d_windows(
                T[:301], np.zeros((301, 2)), fitting_constraints=FAST, seed=seed
            )
            assert np.all(result["Ays"] >= 0.1 - 1e-9)
        _, forced, _ = submov.decompose_2d(T[:301], np.zeros((301, 2)), num_submovements=1, seed=0)
        assert forced[3] == pytest.approx(0.1)  # a 0.1-unit movement fitted to a recording with no movement


class TestOptions:
    def test_seed_is_reproducible(self):
        velocity = reconstruct_velocity(TRUTH_2D, T, 2)
        a = submov.decompose_2d_windows(T, velocity, fitting_constraints=FAST, seed=5)[3]
        b = submov.decompose_2d_windows(T, velocity, fitting_constraints=FAST, seed=5)[3]
        np.testing.assert_array_equal(a["t0s"], b["t0s"])
        np.testing.assert_array_equal(a["Axs"], b["Axs"])

    def test_global_numpy_seed_is_honoured(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        np.random.seed(1)
        a = submov.decompose_1d_windows(T, velocity, fitting_constraints=FAST)[3]
        np.random.seed(1)
        b = submov.decompose_1d_windows(T, velocity, fitting_constraints=FAST)[3]
        np.testing.assert_array_equal(a["parameters"], b["parameters"])

    def test_finite_difference_mode(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        _, _, _, result = submov.decompose_1d_windows(
            T, velocity, submovement_range=(1, 2), fitting_constraints=RELIABLE, seed=0, gradient="finite-difference"
        )
        np.testing.assert_allclose(moving(result, 1), TRUTH_1D, atol=5e-3)

    def test_criteria_accepts_a_poorer_fit_with_fewer_submovements(self):
        # two equal, separate submovements: a single bell leaves about half of the signal unexplained
        truth = np.array([[0.2, 0.5, 1.0], [1.0, 0.5, 1.0]])
        time = T[:201]
        velocity = reconstruct_velocity(truth, time, 1)
        strict = submov.decompose_1d_windows(time, velocity, fitting_constraints=RELIABLE, seed=0)[3]
        lenient = submov.decompose_1d_windows(time, velocity, criteria=0.6, fitting_constraints=RELIABLE, seed=0)[3]
        assert np.sum(np.abs(strict["As"]) > 1e-6) == 2
        assert np.sum(np.abs(lenient["As"]) > 1e-6) == 1

    def test_amplitude_range_is_passed_on(self):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        _, _, _, result = submov.decompose_1d_windows(T, velocity, a_rng=(-0.3, 0.3), fitting_constraints=FAST, seed=0)
        assert np.all(np.abs(result["As"]) <= 0.3 + 1e-9)

    def test_silent_by_default_and_one_line_per_window_when_verbose(self, capsys):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        submov.decompose_1d_windows(T, velocity, fitting_constraints=FAST, seed=0)
        assert capsys.readouterr().out == ""
        errors, _, _, _ = submov.decompose_1d_windows(T, velocity, fitting_constraints=FAST, seed=0, verbose=True)
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == len(errors)
        assert lines[0].startswith("Finished window 1, time since start: 0 hours, 0 minutes")
        assert "processed 100." in lines[-1]

    def test_progress_goes_to_the_logger(self, caplog):
        velocity = reconstruct_velocity(TRUTH_1D, T, 1)
        with caplog.at_level(logging.INFO, logger="submov.windows"):
            errors, _, _, _ = submov.decompose_1d_windows(T, velocity, fitting_constraints=FAST, seed=0)
        assert len(caplog.records) == len(errors)
        assert caplog.records[0].name == "submov.windows"


class TestValidation:
    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="vel must have shape"):
            submov.decompose_2d_windows(T, np.zeros((T.size, 3)))
        with pytest.raises(ValueError, match="vel must have shape"):
            submov.decompose_1d_windows(T, np.zeros(T.size - 1))

    def test_empty_time(self):
        with pytest.raises(ValueError, match="non-empty"):
            submov.decompose_1d_windows([], [])

    @pytest.mark.parametrize("window_size", [0, -1.0])
    def test_window_size_must_be_positive(self, window_size):
        with pytest.raises(ValueError, match="window_size must be > 0"):
            submov.decompose_1d_windows(T, np.zeros(T.size), window_size=window_size)

    def test_empty_submovement_range(self):
        with pytest.raises(ValueError, match="at least one count"):
            submov.decompose_1d_windows(T, np.zeros(T.size), submovement_range=())

    def test_unknown_constraint(self):
        with pytest.raises(ValueError, match="Unknown fitting constraint"):
            submov.decompose_1d_windows(T, np.zeros(T.size), fitting_constraints={"window": 3})
