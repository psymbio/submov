from __future__ import annotations

import pytest

from submov import constraints as C


def test_defaults():
    resolved = C.resolve_fitting_constraints()
    assert resolved == {
        "minOnsetSpacing": 0.167,
        "minDuration": 0.167,
        "maxDuration": 1.0,
        "minUpperBoundTime": 0.1,
        "numRestarts": 20,
        "maxFunEvals": 10**13,
        "maxIter": 5000,
    }
    assert resolved == C.DEFAULT_FITTING_CONSTRAINTS


def test_result_is_a_copy_and_defaults_are_never_mutated():
    resolved = C.resolve_fitting_constraints()
    resolved["numRestarts"] = 1
    C.resolve_fitting_constraints({"maxDuration": 2.0})
    assert C.DEFAULT_FITTING_CONSTRAINTS["numRestarts"] == 20
    assert C.DEFAULT_FITTING_CONSTRAINTS["maxDuration"] == 1.0
    assert C.resolve_pair_cancellation_penalty({"pairCancellationPenaltyWeight": 3})["weight"] == 3.0
    assert C.DEFAULT_PAIR_CANCELLATION_PENALTY["weight"] == 0.0


def test_overrides_are_merged_and_integers_coerced():
    resolved = C.resolve_fitting_constraints({"numRestarts": 5.0, "maxIter": 10.9, "maxDuration": 0.5})
    assert resolved["numRestarts"] == 5 and isinstance(resolved["numRestarts"], int)
    assert resolved["maxIter"] == 10 and isinstance(resolved["maxIter"], int)
    assert resolved["maxDuration"] == 0.5
    assert resolved["minDuration"] == 0.167


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown fitting constraint: minduration"):
        C.resolve_fitting_constraints({"minduration": 0.1})


def test_penalty_keys_are_not_optimiser_constraints():
    with pytest.raises(ValueError, match="Unknown fitting constraint"):
        C.resolve_fitting_constraints({"pairCancellationPenaltyWeight": 1.0})


@pytest.mark.parametrize("bad", [[("numRestarts", 3)], "numRestarts=3", 3])
def test_non_mapping_is_rejected(bad):
    with pytest.raises(ValueError, match="must be a dict"):
        C.resolve_fitting_constraints(bad)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"minOnsetSpacing": 0}, "minOnsetSpacing must be > 0"),
        ({"minOnsetSpacing": -1}, "minOnsetSpacing must be > 0"),
        ({"minDuration": 0}, "minDuration must be > 0"),
        ({"maxDuration": 0}, "maxDuration must be > 0"),
        ({"maxDuration": 0.1}, "maxDuration must be >= minDuration"),
        ({"minUpperBoundTime": 0}, "minUpperBoundTime must be > 0"),
        ({"numRestarts": 0}, "numRestarts must be >= 1"),
        ({"numRestarts": 0.9}, "numRestarts must be >= 1"),
        ({"maxFunEvals": 0}, "maxFunEvals must be >= 1"),
        ({"maxIter": 0}, "maxIter must be >= 1"),
    ],
)
def test_out_of_range_values_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        C.resolve_fitting_constraints(override)


def test_penalty_defaults_and_overrides():
    assert C.resolve_pair_cancellation_penalty() == {"weight": 0.0, "t0Sigma": 0.05, "dSigma": 0.05}
    assert C.resolve_pair_cancellation_penalty({"numRestarts": 3}) == {"weight": 0.0, "t0Sigma": 0.05, "dSigma": 0.05}
    resolved = C.resolve_pair_cancellation_penalty(
        {"pairCancellationPenaltyWeight": 2, "pairCancellationT0Sigma": 0.1, "pairCancellationDSigma": 0.2}
    )
    assert resolved == {"weight": 2.0, "t0Sigma": 0.1, "dSigma": 0.2}


@pytest.mark.parametrize(
    "override, message",
    [
        ({"pairCancellationPenaltyWeight": -0.1}, "pairCancellationPenaltyWeight must be >= 0"),
        ({"pairCancellationT0Sigma": 0}, "pairCancellationT0Sigma must be > 0"),
        ({"pairCancellationDSigma": -1}, "pairCancellationDSigma must be > 0"),
    ],
)
def test_invalid_penalty_is_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        C.resolve_pair_cancellation_penalty(override)


def test_remove_non_optimizer_constraints():
    assert C.remove_non_optimizer_constraints() == {}
    original = {
        "numRestarts": 3,
        "pairCancellationPenaltyWeight": 1.0,
        "pairCancellationT0Sigma": 0.1,
        "pairCancellationDSigma": 0.1,
    }
    assert C.remove_non_optimizer_constraints(original) == {"numRestarts": 3}
    assert len(original) == 4  # input untouched
