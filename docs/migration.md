# Moving from the old scripts

Before `submov` the code was a folder of modules imported by file name
(`decompose.py`, `windows.py`, `movement_decompose_2d.py`, ...). This page lists what changes
when you switch to the package.

## Imports

| Before | Now |
|---|---|
| `from decompose import decompose_2d` | `from submov import decompose_2d` |
| `from windows import decompose_2d_windows` | `from submov import decompose_2d_windows` |
| `from min_jerk import minimum_jerk_velocity_1d` | `from submov import minimum_jerk_velocity_1d` |
| `from constraints import resolve_fitting_constraints` | `from submov import resolve_fitting_constraints` |
| `from metrics import calculate_overlap` | `from submov import calculate_overlap` |
| `from kinematics import prepare_submovement_kinematics` | `from submov import prepare_submovement_kinematics` |
| `from decomposition_engine import decompose_nd` | `from submov import decompose_nd` |
| `from plotting import plot_submovements_2d` | `from submov.plotting import plot_submovements_2d` |
| `from experimental_data_loader import load_tablet_csv_directory` | `from submov import load_tablet_csv_directory` |
| `from movement_decompose_2d import decompose_2D, ...` | `from submov.compat import decompose_2D, ...` |

Function names, positional arguments, return values and dictionary keys are unchanged.

## What behaves the same

* The model functions and `prepare_submovement_kinematics` return bit-for-bit the same numbers.
* The cost function returns the same value to rounding error.
* The optimiser gets the same random starting points (given the same `np.random.seed`),
  the same bounds and the same iteration limits.

## What behaves differently

| Change | Why | How to get the old behaviour |
|---|---|---|
| Fits use the analytic gradient. From the same start the optimiser can stop at a slightly different point, and occasionally in a different local minimum. | 4–72× faster; see [Validation](validation.md). | `gradient="finite-difference"` |
| `decompose_*_windows` no longer print a line per window. | Libraries should be quiet. | `verbose=True`, or enable `INFO` logging for `submov.windows` |
| A one-element `submovement_range` such as `(2,)` works. | It crashed with NumPy 2 and found nothing with NumPy 1. | — |
| A window too short for every candidate count is skipped. | It raised "All-NaN slice encountered". | — |
| `plot_position` / `plot_velocity` return the figure and take `show=False`. | Usable in scripts and tests. | default still calls `plt.show()` |
| `plot_submovements_1d/3d` return the axes they drew on. | Convenience. | — |
| Wrongly shaped `vel` (e.g. three columns passed to `decompose_2d`) raises `ValueError`. | The extra column used to be ignored silently. | — |
| Empty `time` raises `ValueError` instead of `IndexError`; non-increasing `time` raises `ValueError` instead of returning `nan`. | Clear errors. | — |
| The optimiser no longer swallows every exception. | Hidden bugs looked like "no fit found". | — |
| `load_tablet_csv_directory` skips trials too short to filter (fewer than 10 pen-down samples) with a warning, and requires digits after `block`/`trial` in the file name. | The old code crashed on 3–9 samples. | — |

## New options

* `seed=` on every decomposition function: an `int` gives reproducible fits without touching
  NumPy's global state.
* `gradient=` (`"analytic"` or `"finite-difference"`).
* `verbose=` on the windowed functions.
* `MinimumJerkObjective`, `reconstruct_velocity`, `submovement_velocities`,
  `parameters_as_matrix` and `plotting.plot_decomposition` are new helpers.

## The old validation script

`validate_refactor.py` is replaced by the test-suite. Note that its first test called
`minimum_jerk_velocity_1d(t, 0.1, 0.4, 0.8)` with the time vector in the place of the onset
(the signature is `(t0, duration, amplitude, t)`), so it only ever checked an array shape.
