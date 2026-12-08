"""Fitting constraints and optimiser settings.

All decomposition functions accept a ``fitting_constraints`` dictionary.  Any
key that is left out keeps its default.  The key names are the ones used by
the original MATLAB/Python scripts, so existing notebooks keep working.

==================================  =========  ==================================================
Key                                 Default    Meaning
==================================  =========  ==================================================
``minOnsetSpacing``                 0.167      Submovement ``i`` (0-based, in optimiser order)
                                               cannot start before ``i * minOnsetSpacing``
                                               seconds; also sets the latest allowed onset
                                               (window end minus this value).
``minDuration``                     0.167      Shortest allowed submovement, seconds.
``maxDuration``                     1.0        Longest allowed submovement, seconds.
``minUpperBoundTime``               0.1        Floor on the latest allowed onset, so very short
                                               windows still have a feasible onset range.
``numRestarts``                     20         Number of random starting points; the best local
                                               optimum is returned.
``maxFunEvals``                     1e13       Cap on objective evaluations per restart
                                               (clipped to 1e9 when passed to SciPy).
``maxIter``                         5000       Cap on L-BFGS-B iterations per restart.
``pairCancellationPenaltyWeight``   0.0        Weight of the penalty on pairs of submovements
                                               with near-identical timing but different
                                               amplitudes (0 disables it).
``pairCancellationT0Sigma``         0.05       Onset-difference scale of that penalty, seconds.
``pairCancellationDSigma``          0.05       Duration-difference scale of that penalty, seconds.
==================================  =========  ==================================================
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "DEFAULT_FITTING_CONSTRAINTS",
    "DEFAULT_PAIR_CANCELLATION_PENALTY",
    "resolve_fitting_constraints",
    "resolve_pair_cancellation_penalty",
    "remove_non_optimizer_constraints",
]

#: Default optimiser constraints (see the module docstring for the meaning of each key).
DEFAULT_FITTING_CONSTRAINTS: dict[str, Any] = {
    "minOnsetSpacing": 0.167,
    "minDuration": 0.167,
    "maxDuration": 1.0,
    "minUpperBoundTime": 0.1,
    "numRestarts": 20,
    "maxFunEvals": 10**13,
    "maxIter": 5000,
}

#: Default pair-cancellation penalty settings (penalty disabled).
DEFAULT_PAIR_CANCELLATION_PENALTY: dict[str, float] = {
    "weight": 0.0,
    "t0Sigma": 0.05,
    "dSigma": 0.05,
}

_PENALTY_KEYS = {
    "pairCancellationPenaltyWeight": "weight",
    "pairCancellationT0Sigma": "t0Sigma",
    "pairCancellationDSigma": "dSigma",
}


def resolve_fitting_constraints(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge user overrides into the default optimiser constraints and validate.

    Parameters
    ----------
    overrides : dict, optional
        Any subset of the optimiser keys (the first seven rows of the table in
        the module docstring).  Penalty keys are *not* accepted here; strip
        them first with :func:`remove_non_optimizer_constraints`.

    Returns
    -------
    dict
        A new dictionary containing every optimiser key.  ``numRestarts`` and
        ``maxIter`` are converted to ``int``.

    Raises
    ------
    ValueError
        If ``overrides`` is not a dictionary, contains an unknown key, or a
        value is out of range.
    """
    constraints = dict(DEFAULT_FITTING_CONSTRAINTS)
    if overrides is None:
        return constraints
    if not isinstance(overrides, Mapping):
        raise ValueError("fittingConstraints must be a dict")

    for key, value in overrides.items():
        if key not in DEFAULT_FITTING_CONSTRAINTS:
            raise ValueError(f"Unknown fitting constraint: {key}")
        constraints[key] = value

    if constraints["minOnsetSpacing"] <= 0:
        raise ValueError("minOnsetSpacing must be > 0")
    if constraints["minDuration"] <= 0:
        raise ValueError("minDuration must be > 0")
    if constraints["maxDuration"] <= 0:
        raise ValueError("maxDuration must be > 0")
    if constraints["maxDuration"] < constraints["minDuration"]:
        raise ValueError("maxDuration must be >= minDuration")
    if constraints["minUpperBoundTime"] <= 0:
        raise ValueError("minUpperBoundTime must be > 0")
    if int(constraints["numRestarts"]) < 1:
        raise ValueError("numRestarts must be >= 1")
    if constraints["maxFunEvals"] < 1:
        raise ValueError("maxFunEvals must be >= 1")
    if int(constraints["maxIter"]) < 1:
        raise ValueError("maxIter must be >= 1")

    constraints["numRestarts"] = int(constraints["numRestarts"])
    constraints["maxIter"] = int(constraints["maxIter"])
    return constraints


def resolve_pair_cancellation_penalty(overrides: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Extract and validate the pair-cancellation penalty settings.

    The penalty discourages the optimiser from explaining a small movement
    with two large, nearly simultaneous submovements of opposite sign that
    cancel each other.  For every pair ``(i, j)`` it adds

    ``weight * exp(-((t0_i - t0_j) / t0Sigma)**2 - ((D_i - D_j) / dSigma)**2) * |A_i - A_j|**2``

    to the cost.

    Parameters
    ----------
    overrides : dict, optional
        A ``fitting_constraints`` dictionary; only the three
        ``pairCancellation*`` keys are read, everything else is ignored.

    Returns
    -------
    dict
        ``{'weight': ..., 't0Sigma': ..., 'dSigma': ...}``.

    Raises
    ------
    ValueError
        If the weight is negative or a sigma is not positive.
    """
    settings = dict(DEFAULT_PAIR_CANCELLATION_PENALTY)
    if overrides is None:
        return settings

    for source_key, target_key in _PENALTY_KEYS.items():
        if source_key in overrides:
            settings[target_key] = float(overrides[source_key])

    if settings["weight"] < 0:
        raise ValueError("pairCancellationPenaltyWeight must be >= 0")
    if settings["t0Sigma"] <= 0:
        raise ValueError("pairCancellationT0Sigma must be > 0")
    if settings["dSigma"] <= 0:
        raise ValueError("pairCancellationDSigma must be > 0")
    return settings


def remove_non_optimizer_constraints(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a copy of ``overrides`` without the ``pairCancellation*`` keys."""
    if overrides is None:
        return {}
    return {key: value for key, value in overrides.items() if key not in _PENALTY_KEYS}
