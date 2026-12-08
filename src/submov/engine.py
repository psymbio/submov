"""Multi-start bounded optimiser shared by the 1D, 2D and 3D decompositions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .constraints import resolve_fitting_constraints

__all__ = ["decompose_nd", "resolve_random_source", "Seed"]

FloatArray = NDArray[np.float64]

#: Accepted values for every ``seed`` argument in the package.
Seed = None | int | np.random.SeedSequence | np.random.Generator | np.random.RandomState


def resolve_random_source(seed: Seed = None) -> Any:
    """Turn a ``seed`` argument into an object with a ``random(size)`` method.

    Parameters
    ----------
    seed : None, int, SeedSequence, Generator or RandomState
        * ``None`` uses NumPy's global random state, so a script that calls
          ``np.random.seed(...)`` beforehand stays reproducible (this is what
          the original code did).
        * An ``int`` or ``SeedSequence`` creates a fresh
          :func:`numpy.random.default_rng` generator.
        * A ``Generator`` or ``RandomState`` is used as is; successive draws
          advance it.

    Returns
    -------
    object
        ``numpy.random`` itself, a ``Generator`` or a ``RandomState``.
    """
    if seed is None or seed is np.random:
        return np.random
    if isinstance(seed, (np.random.Generator, np.random.RandomState)):
        return seed
    return np.random.default_rng(seed)


def decompose_nd(
    time: FloatArray,
    num_submovements: int,
    lower_bound_per_sub: FloatArray,
    upper_bound_per_sub: FloatArray,
    parameters_per_submovement: int,
    error_function: Callable[[FloatArray], float],
    fit_function: Callable[[FloatArray], FloatArray],
    fitting_constraints: Mapping[str, Any] | None = None,
    *,
    value_and_gradient: Callable[[FloatArray], tuple[float, FloatArray]] | None = None,
    seed: Seed = None,
) -> tuple[float, FloatArray | float, FloatArray | float]:
    """Fit a fixed number of submovements by multi-start L-BFGS-B.

    ``numRestarts`` starting points are drawn uniformly inside the
    per-submovement bounds, each is refined with bounded L-BFGS-B, and the
    result with the lowest cost is returned.

    Parameters
    ----------
    time : ndarray, shape (n_samples,)
        Time base of the window (only its size is used here).
    num_submovements : int
        Number of submovements to fit.
    lower_bound_per_sub, upper_bound_per_sub : ndarray, shape (p,)
        Bounds on ``[t0, D, A_1..A_d]`` for one submovement.  The onset lower
        bound of submovement ``i`` (0-based) is replaced by
        ``i * minOnsetSpacing``.
    parameters_per_submovement : int
        ``p``, the number of parameters of one submovement.
    error_function : callable
        ``error_function(parameters) -> float``, the cost to minimise.
    fit_function : callable
        ``fit_function(parameters) -> ndarray``, evaluated once on the best
        parameters and returned as the third output.
    fitting_constraints : dict, optional
        Optimiser constraints, see :mod:`submov.constraints`.
    value_and_gradient : callable, optional
        ``value_and_gradient(parameters) -> (cost, gradient)``.  When given it
        is used instead of ``error_function`` with finite differences, which
        is several times faster and more accurate.
    seed : None, int, SeedSequence, Generator or RandomState, optional
        Source of the random starting points, see
        :func:`resolve_random_source`.

    Returns
    -------
    best_error : float
        Lowest cost found, ``nan`` if the problem is infeasible.
    best_parameters : ndarray, shape (num_submovements * p,)
        Parameters at the optimum, submovements sorted by onset.  ``nan`` if
        the problem is infeasible.
    best_fit : ndarray
        ``fit_function(best_parameters)``, ``nan`` if the problem is
        infeasible.

    Raises
    ------
    ValueError
        If a lower bound exceeds its upper bound.

    Notes
    -----
    The problem is infeasible, and ``(nan, nan, nan)`` is returned, when the
    window is too short to hold ``num_submovements`` onsets spaced by
    ``minOnsetSpacing``.
    """
    constraints = resolve_fitting_constraints(fitting_constraints)
    size = num_submovements * parameters_per_submovement

    if time.size == 0:
        return np.nan, np.full(size, np.nan), np.nan

    lower_bound_per_sub = np.asarray(lower_bound_per_sub, dtype=float)
    upper_bound_per_sub = np.asarray(upper_bound_per_sub, dtype=float)
    if np.any(lower_bound_per_sub > upper_bound_per_sub):
        raise ValueError("Lower bounds exceed upper bound - infeasible")

    lower = np.tile(lower_bound_per_sub, num_submovements)
    upper = np.tile(upper_bound_per_sub, num_submovements)
    for i in range(num_submovements):
        onset_floor = i * constraints["minOnsetSpacing"]
        if onset_floor > upper_bound_per_sub[0]:
            return np.nan, np.nan, np.nan
        lower[i * parameters_per_submovement] = onset_floor
    bounds = list(zip(lower, upper, strict=True))

    if value_and_gradient is not None:
        objective: Callable[..., Any] = value_and_gradient
        use_gradient = True
    else:

        def objective(parameters: FloatArray) -> float:
            return float(error_function(parameters))

        use_gradient = False

    options = {
        "maxiter": constraints["maxIter"],
        "maxfun": int(min(constraints["maxFunEvals"], 10**9)),
    }
    random_source = resolve_random_source(seed)
    span = upper_bound_per_sub - lower_bound_per_sub

    best_error = np.inf
    best_parameters = None
    for _ in range(constraints["numRestarts"]):
        start = np.empty(size)
        for i in range(num_submovements):
            block = slice(i * parameters_per_submovement, (i + 1) * parameters_per_submovement)
            start[block] = lower_bound_per_sub + span * random_source.random(parameters_per_submovement)

        result = minimize(
            objective,
            x0=start,
            jac=use_gradient,
            method="L-BFGS-B",
            bounds=bounds,
            options=options,
        )
        epsilon = float(result.fun)
        if np.isfinite(epsilon) and epsilon < best_error:
            best_error = epsilon
            best_parameters = result.x

    if best_parameters is None:
        return np.nan, np.nan, np.nan

    matrix = best_parameters.reshape(num_submovements, parameters_per_submovement)
    best_parameters = matrix[np.argsort(matrix[:, 0]), :].ravel()
    return best_error, best_parameters, fit_function(best_parameters)
