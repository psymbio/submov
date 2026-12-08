"""Check that submov computes the same thing as the pre-release implementation.

Two levels are measured:

1. **Cost function.**  Thousands of random parameter vectors (1D/2D/3D, with
   and without the pair-cancellation penalty, with and without submovements
   that run past the end of the data) are evaluated with both
   implementations.
2. **One optimiser run.**  From identical starting points and bounds, a single
   L-BFGS-B run is made with (a) the legacy cost and SciPy's finite-difference
   gradient, exactly as the legacy engine does, (b) the submov cost with
   finite differences and (c) the submov cost with its analytic gradient.

Run:  python benchmarks/run_equivalence.py [--out benchmarks/results/equivalence.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from legacy_reference import decompose as legacy  # noqa: E402
from synthetic import random_movement  # noqa: E402

from submov import MinimumJerkObjective, resolve_pair_cancellation_penalty  # noqa: E402

LEGACY_ERROR = {1: legacy.calculate_error_mj_1d, 2: legacy.calculate_error_mj_2d, 3: legacy.calculate_error_mj_3d}
OPTIONS = {"maxiter": 5000, "maxfun": 10**9}


def cost_function_study(evaluations: int, rng: np.random.Generator) -> dict:
    records = []
    for _ in range(evaluations):
        d = int(rng.integers(1, 4))
        n = int(rng.integers(1, 6))
        dt = float(rng.choice([0.004, 0.005, 1 / 130, 0.01]))
        length = float(rng.uniform(0.4, 3.0))
        t = np.arange(0, length, dt)
        v = rng.normal(size=(t.size, d)).cumsum(axis=0) * 0.05
        v = v[:, 0] if d == 1 else v
        parameters = np.column_stack(
            [rng.uniform(0, length, n), rng.uniform(0.167, 1.0, n), rng.uniform(-5, 5, (n, d))]
        ).ravel()
        weight = float(rng.choice([0.0, 0.0, 0.1, 1.0]))
        penalty = resolve_pair_cancellation_penalty({"pairCancellationPenaltyWeight": weight})

        e_old, fit_old = LEGACY_ERROR[d](parameters, t, v, dt, penalty)
        objective = MinimumJerkObjective(t, v, dt, penalty)
        e_new, fit_new = objective.error_and_fit(parameters)
        assert fit_old.shape == fit_new.shape
        records.append(
            dict(
                dimensions=d,
                count=n,
                penalty=weight > 0,
                extended=bool(fit_old.shape[0] > t.size),
                cost=float(e_old),
                relative_difference=float(abs(e_old - e_new) / max(abs(e_old), 1e-300)),
                fit_difference=float(np.max(np.abs(fit_old - fit_new))),
            )
        )
    return dict(records=records)


def bounds_for(d: int, count: int, t_end: float):
    lower = np.array([0.0, 0.167] + [-5.0, 0.1, -5.0][:d]) if d > 1 else np.array([0.0, 0.167, -5.0])
    upper = np.array([max(t_end - 0.167, 0.1), 1.0] + [5.0] * d)
    lb, ub = np.tile(lower, count), np.tile(upper, count)
    lb[:: d + 2] = np.arange(count) * 0.167
    return lower, upper, list(zip(lb, ub, strict=True))


def single_run_study(movements: int, starts: int, rng: np.random.Generator) -> dict:
    records = []
    for d in (1, 2, 3):
        for count in (1, 2, 3, 4):
            for _ in range(movements):
                t, v, _ = random_movement(rng, d, count)
                dt = float(t[1] - t[0])
                penalty = {"weight": 0.0, "t0Sigma": 0.05, "dSigma": 0.05}
                objective = MinimumJerkObjective(t, v)
                lower, upper, bounds = bounds_for(d, count, t[-1])

                def legacy_cost(p, d=d, t=t, v=v, dt=dt, penalty=penalty):
                    return float(LEGACY_ERROR[d](p, t, v, dt, penalty)[0])

                for _ in range(starts):
                    x0 = np.concatenate([lower + (upper - lower) * rng.random(d + 2) for _ in range(count)])
                    kw = dict(x0=x0, method="L-BFGS-B", bounds=bounds, options=OPTIONS)
                    r_legacy = minimize(legacy_cost, **kw)
                    r_fd = minimize(lambda p, objective=objective: float(objective(p)), **kw)
                    r_an = minimize(objective.value_and_gradient, jac=True, **kw)
                    records.append(
                        dict(
                            dimensions=d,
                            count=count,
                            cost_legacy=float(r_legacy.fun),
                            cost_fd=float(r_fd.fun),
                            cost_analytic=float(r_an.fun),
                            evals_legacy=int(r_legacy.nfev),
                            evals_fd=int(r_fd.nfev),
                            evals_analytic=int(r_an.nfev),
                            param_diff_fd=float(np.max(np.abs(r_legacy.x - r_fd.x))),
                            param_diff_analytic=float(np.max(np.abs(r_legacy.x - r_an.x))),
                        )
                    )
            print(f"single runs: {d}D K={count} done", flush=True)
    return dict(records=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluations", type=int, default=5000)
    parser.add_argument("--movements", type=int, default=4)
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results" / "equivalence.json")
    args = parser.parse_args()

    rng = np.random.default_rng(424242)
    cost = cost_function_study(args.evaluations, rng)
    worst = max(r["relative_difference"] for r in cost["records"])
    print(f"cost function: {len(cost['records'])} evaluations, largest relative difference {worst:.2e}", flush=True)
    runs = single_run_study(args.movements, args.starts, rng)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(cost_function=cost, single_runs=runs), indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
