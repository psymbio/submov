"""Ground-truth study: does the decomposition return the submovements that were put in?

Four experiments on synthetic movements built from known minimum-jerk
submovements (all with the default constraints and amplitude ranges unless
stated):

``restarts``    Clean movements, known number of submovements.  200 optimiser
                runs per movement, each from a random start, plus one run
                started at the true parameters.  Gives the chance that a fit
                with *n* restarts finds the best optimum and matches the truth.
``noise``       The same movements with white noise added to the velocity
                (200 restarts, so the search itself is not the limiting factor).
``direction``   Two overlapping 2D submovements at a varying angle: shows the
                bias caused by the tangential-speed term of the cost.
``windows``     Long recordings decomposed with the sliding-window functions,
                where the number of submovements is not given.

Run:  python benchmarks/run_recovery.py [--experiment all] [--movements 60]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import (  # noqa: E402
    is_recovered,
    match_submovements,
    parameter_errors,
    random_movement,
    random_sequence,
)

import submov  # noqa: E402
from submov import MinimumJerkObjective, reconstruct_velocity  # noqa: E402

OPTIONS = {"maxiter": 5000, "maxfun": 10**9}
DECOMPOSE = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
WINDOWS = {1: submov.decompose_1d_windows, 2: submov.decompose_2d_windows}


def default_bounds(d: int, count: int, t_end: float, y_range=(0.1, 5.0)):
    """Bounds exactly as the decomposition builds them from the defaults."""
    ranges = [(-5.0, 5.0)] if d == 1 else [(-5.0, 5.0), y_range, (-5.0, 5.0)][:d]
    lower = np.array([0.0, 0.167] + [r[0] for r in ranges])
    upper = np.array([max(t_end - 0.167, 0.1), 1.0] + [r[1] for r in ranges])
    lb, ub = np.tile(lower, count), np.tile(upper, count)
    lb[:: d + 2] = np.arange(count) * 0.167
    return lower, upper, list(zip(lb, ub, strict=True))


def local_fit(objective, x0, bounds):
    return minimize(objective.value_and_gradient, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=OPTIONS)


def many_starts(t, v, truth, starts, rng):
    """Run ``starts`` independent optimisations plus one started at the truth."""
    d, count = truth.shape[1] - 2, truth.shape[0]
    objective = MinimumJerkObjective(t, v)
    lower, upper, bounds = default_bounds(d, count, t[-1])
    costs, recovered = [], []
    for _ in range(starts):
        x0 = np.concatenate([lower + (upper - lower) * rng.random(d + 2) for _ in range(count)])
        result = local_fit(objective, x0, bounds)
        costs.append(float(result.fun))
        recovered.append(is_recovered(result.x, truth))
    from_truth = local_fit(objective, truth.ravel(), bounds)
    onset, duration, amplitude = parameter_errors(from_truth.x, truth)
    return dict(
        dimensions=d,
        count=count,
        costs=costs,
        recovered=recovered,
        cost_at_truth=float(objective(truth.ravel())),
        cost_from_truth=float(from_truth.fun),
        from_truth_errors=[onset, duration, amplitude],
    )


def experiment_restarts(movements: int, starts: int) -> list[dict]:
    rng = np.random.default_rng(1)
    records = []
    for d in (1, 2, 3):
        for count in (1, 2, 3, 4):
            begin = time.perf_counter()
            for _ in range(movements):
                t, v, truth = random_movement(rng, d, count)
                records.append(many_starts(t, v, truth, starts, rng))
            print(f"restarts: {d}D K={count} done in {time.perf_counter() - begin:.0f}s", flush=True)
    return records


def experiment_noise(movements: int, restarts: int) -> list[dict]:
    """The same clean movements at every noise level, so the levels can be compared directly."""
    rng = np.random.default_rng(2)
    records = []
    for d, count in ((1, 2), (2, 2), (2, 3)):
        for _ in range(movements):
            t, clean, truth = random_movement(rng, d, count)
            speed = np.abs(clean) if d == 1 else np.linalg.norm(clean, axis=1)
            for noise in (0.0, 0.02, 0.05, 0.10, 0.20):
                v = clean + rng.normal(0.0, noise * speed.max(), clean.shape) if noise > 0 else clean
                error, parameters, _ = DECOMPOSE[d](
                    t, v, num_submovements=count, fitting_constraints={"numRestarts": restarts}, seed=rng
                )
                onset, duration, amplitude = parameter_errors(parameters, truth)
                records.append(
                    dict(
                        noise=noise,
                        dimensions=d,
                        count=count,
                        error=float(error),
                        onset_error=onset,
                        duration_error=duration,
                        amplitude_error=amplitude,
                        recovered=bool(is_recovered(parameters, truth, 0.03, 0.06, 0.1)),
                    )
                )
        print(f"noise: {d}D K={count} done", flush=True)
    return records


def experiment_direction() -> list[dict]:
    """Two unit-amplitude 2D submovements, 50 % overlap in time, at a varying angle."""
    t = np.arange(0.0, 2.0 + 0.0025, 0.005)
    records = []
    for overlap in (0.25, 0.5, 0.75):
        for angle in np.arange(0, 181, 15):
            a = np.deg2rad(angle)
            truth = np.array([[0.2, 0.6, 0.0, 1.0], [0.2 + 0.6 * (1 - overlap), 0.6, np.sin(a), np.cos(a)]])
            v = reconstruct_velocity(truth, t, 2)
            objective = MinimumJerkObjective(t, v)
            _, _, bounds = default_bounds(2, 2, t[-1], y_range=(-5.0, 5.0))
            result = local_fit(objective, truth.ravel(), bounds)
            estimate = result.x.reshape(2, 4)
            records.append(
                dict(
                    overlap=overlap,
                    angle=float(angle),
                    cost_at_truth=float(objective(truth.ravel())),
                    cost_at_optimum=float(result.fun),
                    onset_error=float(np.max(np.abs(estimate[:, 0] - truth[:, 0]))),
                    duration_error=float(np.max(np.abs(estimate[:, 1] - truth[:, 1]))),
                    amplitude_error=float(np.max(np.abs(estimate[:, 2:] - truth[:, 2:]))),
                )
            )
    return records


def experiment_windows(sequences: int) -> list[dict]:
    records = []
    for d in (1, 2):
        for restarts in (20, 200):
            rng = np.random.default_rng(300 + d)  # same recordings for both settings
            for index in range(sequences):
                t, v, truth = random_sequence(rng, d)
                begin = time.perf_counter()
                _, _, _, result = WINDOWS[d](
                    t, v, fitting_constraints={"numRestarts": restarts}, seed=1000 * restarts + index
                )
                elapsed = time.perf_counter() - begin
                amplitudes = [result["As"]] if d == 1 else [result["Axs"], result["Ays"]]
                estimate = np.column_stack([result["t0s"], result["Ds"], *amplitudes])
                pairs, recall, precision = match_submovements(estimate, truth)
                matched = (
                    np.array([[*estimate[i], *truth[j]] for i, j in pairs]) if pairs else np.empty((0, 2 * (d + 2)))
                )
                residual = np.asarray(result["reconstructedVelocity"]) - v
                records.append(
                    dict(
                        dimensions=d,
                        restarts=restarts,
                        true_count=int(len(truth)),
                        found_count=int(len(estimate)),
                        recall=recall,
                        precision=precision,
                        seconds=elapsed,
                        reconstruction_error=float(np.sum(residual**2) / np.sum(v**2)),
                        matched=matched.tolist(),
                    )
                )
            print(f"windows: {d}D with {restarts} restarts done", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="all", choices=["all", "restarts", "noise", "direction", "windows"])
    parser.add_argument("--movements", type=int, default=60)
    parser.add_argument("--starts", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    experiments = {
        "direction": experiment_direction,
        "restarts": lambda: experiment_restarts(args.movements, args.starts),
        "noise": lambda: experiment_noise(max(2 * args.movements // 3, 1), 200),
        "windows": lambda: experiment_windows(max(args.movements // 3, 1)),
    }
    for name, run in experiments.items():
        if args.experiment in ("all", name):
            path = args.out_dir / f"recovery_{name}.json"
            path.write_text(json.dumps(run(), indent=1))
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
