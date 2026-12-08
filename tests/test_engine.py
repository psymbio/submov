"""The multi-start optimiser, exercised with simple analytic objectives."""

from __future__ import annotations

import numpy as np
import pytest

from submov import decompose_nd
from submov.engine import resolve_random_source

TIME = np.linspace(0, 2, 5)
LOWER = np.array([0.0, 0.2, -5.0])
UPPER = np.array([1.8, 1.0, 5.0])


def quadratic(target):
    target = np.asarray(target, dtype=float)

    def value(parameters):
        return float(np.sum((parameters - target) ** 2))

    def value_and_gradient(parameters):
        return value(parameters), 2 * (parameters - target)

    return value, value_and_gradient


def run(target, count, constraints=None, **kwargs):
    value, _ = quadratic(target)
    return decompose_nd(TIME, count, LOWER, UPPER, 3, value, lambda p: p * 2, constraints, **kwargs)


def test_finds_the_minimum_and_applies_the_fit_function():
    error, parameters, fit = run([0.5, 0.6, 1.5], 1, {"numRestarts": 2}, seed=0)
    assert error == pytest.approx(0.0, abs=1e-8)
    np.testing.assert_allclose(parameters, [0.5, 0.6, 1.5], atol=1e-5)
    np.testing.assert_array_equal(fit, parameters * 2)


def test_result_is_sorted_by_onset():
    target = [1.5, 0.5, 1.0, 0.3, 0.4, -2.0]  # second submovement starts first
    _, parameters, _ = run(target, 2, {"numRestarts": 2}, seed=0)
    np.testing.assert_allclose(parameters, [0.3, 0.4, -2.0, 1.5, 0.5, 1.0], atol=1e-5)


def test_bounds_are_respected():
    _, parameters, _ = run([5.0, 3.0, -9.0], 1, {"numRestarts": 2}, seed=0)
    np.testing.assert_allclose(parameters, [1.8, 1.0, -5.0], atol=1e-5)


def test_onset_of_submovement_i_cannot_be_before_i_times_the_spacing():
    target = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0]  # all three "want" onset 0
    _, parameters, _ = run(target, 3, {"numRestarts": 2, "minOnsetSpacing": 0.3}, seed=0)
    np.testing.assert_allclose(parameters.reshape(3, 3)[:, 0], [0.0, 0.3, 0.6], atol=1e-5)


def test_too_many_submovements_for_the_window_gives_nan():
    result = run([0.0] * 9, 3, {"minOnsetSpacing": 1.0})  # third onset floor (2.0) > latest onset (1.8)
    assert all(np.isnan(value) for value in result)


def test_empty_time_gives_nan_filled_parameters():
    value, _ = quadratic([0.5, 0.5, 0.5])
    error, parameters, fit = decompose_nd(np.array([]), 2, LOWER, UPPER, 3, value, lambda p: p)
    assert np.isnan(error) and np.isnan(fit)
    assert parameters.shape == (6,) and np.isnan(parameters).all()


def test_inverted_bounds_are_rejected():
    value, _ = quadratic([0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="Lower bounds exceed upper bound"):
        decompose_nd(TIME, 1, UPPER, LOWER, 3, value, lambda p: p)


def test_invalid_constraints_are_rejected():
    with pytest.raises(ValueError, match="Unknown fitting constraint"):
        run([0.5, 0.5, 0.5], 1, {"restarts": 3})


def test_no_finite_result_gives_nan():
    result = decompose_nd(TIME, 1, LOWER, UPPER, 3, lambda p: np.nan, lambda p: p, {"numRestarts": 2}, seed=0)
    assert all(np.isnan(value) for value in result)


class CountingSource:
    """Stands in for a random generator and records how it is used."""

    def __init__(self):
        self.calls = []

    def random(self, size):
        self.calls.append(size)
        return np.full(size, 0.5)


def test_one_draw_per_submovement_per_restart(monkeypatch):
    source = CountingSource()
    monkeypatch.setattr("submov.engine.resolve_random_source", lambda seed: source)
    run([0.5, 0.5, 0.5] * 2, 2, {"numRestarts": 7})
    assert source.calls == [3] * 14


def test_best_of_all_restarts_is_returned(monkeypatch):
    """A cost with two basins: only starts on the right reach the global minimum."""

    def cost(parameters):
        x = parameters[2]
        return float(min((x + 3) ** 2 + 1.0, (x - 3) ** 2))

    class Source:
        draws = iter([[0.5, 0.5, 0.1], [0.5, 0.5, 0.9], [0.5, 0.5, 0.2]])

        def random(self, size):
            return np.array(next(self.draws))

    monkeypatch.setattr("submov.engine.resolve_random_source", lambda seed: Source())
    error, parameters, _ = decompose_nd(TIME, 1, LOWER, UPPER, 3, cost, lambda p: p, {"numRestarts": 3})
    assert error == pytest.approx(0.0, abs=1e-8)
    assert parameters[2] == pytest.approx(3.0, abs=1e-4)


def test_analytic_gradient_is_used_when_given():
    value, value_and_gradient = quadratic([0.5, 0.6, 1.5])
    calls = {"value": 0, "gradient": 0}

    def counted_value(parameters):
        calls["value"] += 1
        return value(parameters)

    def counted_gradient(parameters):
        calls["gradient"] += 1
        return value_and_gradient(parameters)

    error, parameters, _ = decompose_nd(
        TIME,
        1,
        LOWER,
        UPPER,
        3,
        counted_value,
        lambda p: p,
        {"numRestarts": 3},
        value_and_gradient=counted_gradient,
        seed=1,
    )
    assert calls["value"] == 0 and calls["gradient"] > 0
    np.testing.assert_allclose(parameters, [0.5, 0.6, 1.5], atol=1e-6)

    calls.update(value=0, gradient=0)
    decompose_nd(TIME, 1, LOWER, UPPER, 3, counted_value, lambda p: p, {"numRestarts": 3}, seed=1)
    assert calls["gradient"] == 0
    assert calls["value"] > 3 * 4  # finite differences: several evaluations per iteration


def test_iteration_and_evaluation_limits_are_passed_to_the_optimiser(monkeypatch):
    import submov.engine as engine

    seen = []
    original = engine.minimize
    monkeypatch.setattr(engine, "minimize", lambda *a, **k: seen.append(k["options"]) or original(*a, **k))
    run([0.5, 0.6, 1.5], 1, {"numRestarts": 2, "maxIter": 7, "maxFunEvals": 123}, seed=0)
    assert seen == [{"maxiter": 7, "maxfun": 123}] * 2
    seen.clear()
    run([0.5, 0.6, 1.5], 1, {"numRestarts": 1}, seed=0)
    assert seen == [{"maxiter": 5000, "maxfun": 10**9}]  # the default 1e13 evaluations is clipped


class TestRandomSource:
    def test_none_is_the_global_state(self):
        assert resolve_random_source(None) is np.random
        assert resolve_random_source(np.random) is np.random

    def test_generators_are_passed_through(self):
        generator, state = np.random.default_rng(1), np.random.RandomState(1)
        assert resolve_random_source(generator) is generator
        assert resolve_random_source(state) is state

    def test_int_and_seed_sequence_make_a_generator(self):
        a = resolve_random_source(5).random(3)
        b = resolve_random_source(5).random(3)
        c = resolve_random_source(np.random.SeedSequence(5)).random(3)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(a, np.random.default_rng(5).random(3))

    def test_seed_argument_makes_runs_reproducible(self):
        first = run([0.5, 0.6, 1.5], 1, {"numRestarts": 2}, seed=42)
        second = run([0.5, 0.6, 1.5], 1, {"numRestarts": 2}, seed=42)
        np.testing.assert_array_equal(first[1], second[1])

    def test_global_seed_makes_runs_reproducible(self):
        np.random.seed(9)
        first = run([0.5, 0.6, 1.5], 1, {"numRestarts": 2})
        np.random.seed(9)
        second = run([0.5, 0.6, 1.5], 1, {"numRestarts": 2})
        np.testing.assert_array_equal(first[1], second[1])

    def test_a_shared_generator_advances_between_calls(self):
        generator = np.random.default_rng(0)
        run([0.5, 0.6, 1.5], 1, {"numRestarts": 2}, seed=generator)
        assert generator.random() != np.random.default_rng(0).random()
