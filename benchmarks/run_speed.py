"""Time the released package against the frozen pre-release implementation.

Every movement is fitted three times from the *same* random starting points
(the same ``RandomState`` seed):

``legacy``     the pre-release code in ``tests/legacy_reference``
``fd``         submov with ``gradient='finite-difference'`` (vectorised cost only)
``analytic``   submov defaults (vectorised cost + exact gradient)

Run:  python benchmarks/run_speed.py [--movements 5] [--out benchmarks/results/speed.json]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from legacy_reference import decompose as legacy  # noqa: E402
from legacy_reference import windows as legacy_windows  # noqa: E402
from synthetic import random_movement, random_sequence  # noqa: E402

import submov  # noqa: E402

LEGACY = {1: legacy.decompose_1d, 2: legacy.decompose_2d, 3: legacy.decompose_3d}
NEW = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return time.perf_counter() - start, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--movements", type=int, default=5, help="movements per (dimension, count) cell")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results" / "speed.json")
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    fits = []
    for dimensions in (1, 2, 3):
        for count in (1, 2, 3, 4):
            for index in range(args.movements):
                t, v, truth = random_movement(rng, dimensions, count)
                seed = 1000 * dimensions + 100 * count + index
                np.random.seed(seed)
                t_legacy, (e_legacy, p_legacy, _) = timed(LEGACY[dimensions], t, v, num_submovements=count)
                t_fd, (e_fd, p_fd, _) = timed(
                    NEW[dimensions],
                    t,
                    v,
                    num_submovements=count,
                    seed=np.random.RandomState(seed),
                    gradient="finite-difference",
                )
                t_an, (e_an, p_an, _) = timed(
                    NEW[dimensions], t, v, num_submovements=count, seed=np.random.RandomState(seed)
                )
                fits.append(
                    dict(
                        dimensions=dimensions,
                        count=count,
                        samples=int(t.size),
                        time_legacy=t_legacy,
                        time_fd=t_fd,
                        time_analytic=t_an,
                        error_legacy=float(e_legacy),
                        error_fd=float(e_fd),
                        error_analytic=float(e_an),
                        param_diff_fd=float(np.max(np.abs(p_legacy - p_fd))),
                        param_diff_analytic=float(np.max(np.abs(p_legacy - p_an))),
                    )
                )
                print(
                    f"{dimensions}D K={count} #{index}: legacy {t_legacy:6.2f}s  fd {t_fd:5.2f}s  "
                    f"analytic {t_an:5.3f}s  ({t_legacy / t_an:4.0f}x)  "
                    f"errors {e_legacy:.2e} / {e_fd:.2e} / {e_an:.2e}",
                    flush=True,
                )

    windows = []
    for dimensions in (1, 2):
        t, v, truth = random_sequence(np.random.default_rng(11 + dimensions), dimensions, length=12.0)
        old = {1: legacy_windows.decompose_1d_windows, 2: legacy_windows.decompose_2d_windows}[dimensions]
        new = {1: submov.decompose_1d_windows, 2: submov.decompose_2d_windows}[dimensions]
        np.random.seed(77)
        with contextlib.redirect_stdout(io.StringIO()):
            t_legacy, (_, _, _, d_legacy) = timed(old, t, v)
        t_fd, (_, _, _, d_fd) = timed(new, t, v, seed=np.random.RandomState(77), gradient="finite-difference")
        t_an, (_, _, _, d_an) = timed(new, t, v, seed=np.random.RandomState(77))
        windows.append(
            dict(
                dimensions=dimensions,
                length=12.0,
                samples=int(t.size),
                true_count=int(len(truth)),
                time_legacy=t_legacy,
                time_fd=t_fd,
                time_analytic=t_an,
                count_legacy=int(len(d_legacy["t0s"])),
                count_fd=int(len(d_fd["t0s"])),
                count_analytic=int(len(d_an["t0s"])),
            )
        )
        print(f"{dimensions}D windows (12 s): legacy {t_legacy:.1f}s  fd {t_fd:.1f}s  analytic {t_an:.2f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            dict(
                environment=dict(
                    python=platform.python_version(),
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    machine=platform.machine(),
                    submov=submov.__version__,
                ),
                fits=fits,
                windows=windows,
            ),
            indent=1,
        )
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
