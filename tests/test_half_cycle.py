"""One half cycle of a rhythmic movement fitted with 1, 2, 3 and 4 submovements.

A half cycle is one stroke of a sinusoidal back-and-forth movement, from one reversal to the
next: the position follows ``A / 2 * (1 - cos(pi * t / T))`` and the velocity is a half sine
that covers the distance ``A`` in ``T`` seconds.  A half sine is close to, but not exactly, a
minimum-jerk bell, so the fitting error is small and non-zero, and it is known in advance:

==========  =================  =====================================================
count ``n``  error              what the fit looks like
==========  =================  =====================================================
1            2.30 %             one bell as long as allowed (``maxDuration`` = T = 1 s)
1            1.78 %             the same with the duration free: 4 % longer than T
2            0.30 %             two equal, overlapping bells
3            at most 0.14 %     1D: 0.07 % using a cancelling pair; 2D/3D: 0.09-0.13 %
4            at most 0.10 %     1D: 0.04-0.06 %; 2D/3D: 0.06-0.08 %, depending on the run
==========  =================  =====================================================

The values do not depend on the amplitude, the direction or the sampling rate.  They are for
T = 1 s with the default constraints; the last tests show what changes for other durations.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

import submov
from submov import reconstruct_velocity

DECOMPOSE = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
# unit vectors; y is positive because the default y_rng only allows positive y amplitudes
DIRECTION = {1: np.array([1.0]), 2: np.array([0.6, 0.8]), 3: np.array([0.48, 0.8, 0.36])}
COUNTS = (1, 2, 3, 4)


def half_cycle(dimensions=1, duration=1.0, amplitude=1.0, dt=0.005):
    """Time and velocity of one half cycle that covers ``amplitude`` in ``duration`` seconds."""
    time = np.arange(0.0, duration + dt / 2, dt)
    speed = amplitude * np.pi / (2 * duration) * np.sin(np.pi * time / duration)
    if dimensions == 1:
        return time, speed
    return time, speed[:, None] * DIRECTION[dimensions][None, :]


@cache
def fitted(dimensions):
    """The 1 s half cycle fitted with 1, 2, 3 and 4 submovements (200 restarts, fixed seed)."""
    time, velocity = half_cycle(dimensions)
    errors, parameters, _ = DECOMPOSE[dimensions](
        time, velocity, num_submovements=list(COUNTS), fitting_constraints={"numRestarts": 200}, seed=0
    )
    return time, velocity, errors, [p.reshape(-1, dimensions + 2) for p in parameters]


def test_the_half_cycle_covers_the_amplitude():
    time, velocity = half_cycle(amplitude=0.7, duration=0.8)
    assert (time[0], time[-1]) == pytest.approx((0.0, 0.8))
    assert velocity[0] == 0 and velocity[-1] == pytest.approx(0, abs=1e-12)
    assert np.sum((velocity[1:] + velocity[:-1]) / 2 * np.diff(time)) == pytest.approx(0.7, rel=1e-4)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
class TestErrorsForOneToFourSubmovements:
    def test_one_submovement(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert errors[0] == pytest.approx(0.02296, rel=2e-3)

    def test_two_submovements(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert errors[1] == pytest.approx(0.003005, rel=5e-3)

    def test_three_submovements(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert 0 < errors[2] <= 0.0014

    def test_four_submovements(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert 0 < errors[3] <= 0.0010

    def test_errors_fall_as_submovements_are_added(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert errors[0] > 7 * errors[1]  # the second submovement removes most of the misfit
        assert errors[1] > 2 * errors[2]
        assert errors[3] < errors[1]  # four are not always better than three, but always better than two

    def test_every_count_is_below_the_windowed_acceptance_threshold(self, dimensions):
        _, _, errors, _ = fitted(dimensions)
        assert np.all(errors < 0.05)

    @pytest.mark.parametrize("count, largest_residual", [(1, 0.18), (2, 0.11), (3, 0.085), (4, 0.075)])
    def test_largest_velocity_residual(self, dimensions, count, largest_residual):
        """Worst point of the fit as a fraction of peak speed; it sits on the steep flanks near the ends."""
        time, velocity, _, parameters = fitted(dimensions)
        residual = np.abs(reconstruct_velocity(parameters[count - 1], time, dimensions) - velocity)
        assert residual.max() / np.abs(velocity).max() <= largest_residual
        worst = time[np.argmax(residual.reshape(time.size, -1).max(axis=1))]
        assert min(worst, 1.0 - worst) < 0.15

    @pytest.mark.parametrize("count, shortfall", [(1, 0.082), (2, 0.018), (3, 0.010), (4, 0.010)])
    def test_distance_covered(self, dimensions, count, shortfall):
        """The summed amplitudes fall short of the true distance, by 8 % with one submovement."""
        _, _, _, parameters = fitted(dimensions)
        covered = parameters[count - 1][:, 2:].sum(axis=0)
        np.testing.assert_allclose(covered / np.linalg.norm(covered), DIRECTION[dimensions], atol=1e-3)
        assert 1 - shortfall <= np.linalg.norm(covered) < 1.0

    def test_submovements_stay_within_the_half_cycle(self, dimensions):
        """Onsets are inside; the last submovement may run a few hundredths of a second past the end."""
        _, _, _, parameters = fitted(dimensions)
        for estimate in parameters:
            assert np.all(estimate[:, 0] >= 0)
            assert np.all(estimate[:, 0] + estimate[:, 1] <= 1.0 + 0.08)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
class TestShapeOfTheFits:
    def test_one_submovement_spans_the_whole_half_cycle(self, dimensions):
        _, _, _, parameters = fitted(dimensions)
        onset, duration, *amplitude = parameters[0][0]
        assert onset == pytest.approx(0.0, abs=1e-6)
        assert duration == pytest.approx(1.0)  # held at maxDuration; it would be 1.04 s if free
        np.testing.assert_allclose(amplitude, 0.9186 * DIRECTION[dimensions], atol=1e-3)

    def test_two_submovements_split_it_into_equal_overlapping_halves(self, dimensions):
        _, _, _, parameters = fitted(dimensions)
        first, second = parameters[1]
        assert first[0] == pytest.approx(0.0, abs=1e-3) and second[0] == pytest.approx(0.318, abs=0.01)
        assert first[1] == pytest.approx(0.69, abs=0.02) and second[1] == pytest.approx(0.71, abs=0.02)
        for row in (first, second):
            np.testing.assert_allclose(row[2:], 0.49 * DIRECTION[dimensions], atol=0.01)
        assert first[0] + first[1] - second[0] == pytest.approx(0.37, abs=0.02)  # seconds of overlap


def test_three_submovements_in_1d_use_a_cancelling_pair():
    """With a free sign the third submovement is negative: lower error, less plausible movement."""
    time, velocity = half_cycle()
    error, parameters, _ = submov.decompose_1d(
        time, velocity, num_submovements=3, fitting_constraints={"numRestarts": 600}, seed=0
    )
    amplitudes = parameters.reshape(3, 3)[:, 2]
    assert amplitudes.min() < -0.1 and amplitudes.max() > 1.0  # one overshoots, one pulls back
    assert error == pytest.approx(0.00070, rel=0.05)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_three_submovements_in_2d_and_3d_all_move_forward(dimensions):
    """The default y_rng forbids a backward submovement, so the error stays higher than in 1D.

    Most runs end at 0.13 %; a better all-forward fit (0.09 %) exists and is found now and then.
    """
    _, _, errors, parameters = fitted(dimensions)
    assert np.all(parameters[2][:, 2:] @ DIRECTION[dimensions] > 0)
    assert 0.0008 < errors[2] < 0.0014
    assert errors[2] > 0.00070 * 1.05  # above the 1D optimum


class TestWhatTheErrorsDependOn:
    @pytest.mark.parametrize("amplitude, dt", [(0.3, 0.005), (2.0, 0.002), (1.0, 0.01)])
    def test_not_on_amplitude_or_sampling_rate(self, amplitude, dt):
        time, velocity = half_cycle(amplitude=amplitude, dt=dt)
        errors, _, _ = submov.decompose_1d(
            time, velocity, num_submovements=[1, 2], fitting_constraints={"numRestarts": 200}, seed=0
        )
        np.testing.assert_allclose(errors, [0.02296, 0.003005], rtol=5e-3)

    @pytest.mark.parametrize("duration", [0.6, 1.0, 1.5])
    def test_one_submovement_with_a_free_duration(self, duration):
        """Best single bell for a half sine: 4 % longer, 94 % of the distance, 1.78 % error."""
        time, velocity = half_cycle(duration=duration)
        error, parameters, _ = submov.decompose_1d(
            time, velocity, num_submovements=1, fitting_constraints={"maxDuration": 2.0, "numRestarts": 120}, seed=0
        )
        assert error == pytest.approx(0.01778, rel=2e-3)
        np.testing.assert_allclose(parameters, [0.0, 1.0402 * duration, 0.9393], atol=2e-3)

    def test_half_cycle_longer_than_the_duration_limit(self):
        """A 1.5 s half cycle cannot be one submovement while maxDuration is 1 s."""
        time, velocity = half_cycle(duration=1.5)
        errors, parameters, _ = submov.decompose_1d(
            time, velocity, num_submovements=[1, 2], fitting_constraints={"numRestarts": 200}, seed=0
        )
        assert errors[0] == pytest.approx(0.2031, rel=5e-3)
        assert parameters[0][1] == pytest.approx(1.0)
        assert errors[1] == pytest.approx(0.004857, rel=1e-2)


def test_windowed_decomposition_reports_one_submovement_for_a_half_cycle():
    """2.3 % is under the 5 % acceptance threshold, so the windowed functions stop at one.

    The half cycle is followed by half a second of rest: a submovement that ends exactly on the
    last sample is accepted or deferred depending on rounding in the last digit of its onset.
    """
    time, velocity = half_cycle()
    rest = np.arange(1, 101) * 0.005
    time, velocity = np.concatenate([time, time[-1] + rest]), np.concatenate([velocity, np.zeros(rest.size)])
    errors, _, _, result = submov.decompose_1d_windows(time, velocity, fitting_constraints={"numRestarts": 200}, seed=0)
    moving = np.abs(result["As"]) > 1e-6
    assert moving.sum() == 1
    found = np.array([result["t0s"][moving][0], result["Ds"][moving][0], result["As"][moving][0]])
    np.testing.assert_allclose(found, [0.0, 1.0, 0.9186], atol=5e-3)
    assert errors[0] == pytest.approx(0.02296, rel=1e-2)
