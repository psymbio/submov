# submov

Decompose movements into **minimum-jerk submovements** in one, two or three dimensions.

Given a velocity recording, `submov` finds the onset, duration and amplitude of the
bell-shaped submovements whose sum best reproduces it — for a single movement, or with a
sliding window for a long recording.

## Install

```bash
pip install submov
```

Python ≥ 3.10; NumPy, SciPy and Matplotlib are installed automatically.

## Use

```python
import numpy as np
from submov import decompose_2d, decompose_2d_windows, reconstruct_velocity

# a synthetic movement made of two submovements: [onset, duration, Ax, Ay] each
truth = [0.10, 0.50, 1.0, 0.5,
         0.70, 0.60, -0.5, 0.8]
time = np.arange(0.0, 1.5, 0.005)
vel = reconstruct_velocity(truth, time, dimensions=2)

# one movement, known number of submovements
error, parameters, fit = decompose_2d(time, vel, num_submovements=2, seed=0)
print(parameters.reshape(-1, 4).round(3))
# [[ 0.1  0.5  1.   0.5]
#  [ 0.7  0.6 -0.5  0.8]]

# a long recording, unknown number of submovements
_, _, _, result = decompose_2d_windows(time, vel, seed=0)
result["t0s"], result["Ds"], result["Axs"], result["Ays"]
```

## Examples

Three scripts in [`examples/`](examples/) build a movement with a known answer, decompose it,
print the result and save the figure shown here. Run them from a checkout:

```bash
python examples/01_single_movement.py
python examples/02_long_recording.py
python examples/03_half_cycle.py
```

**One movement, three submovements** (`01_single_movement.py`). Left: the path, measured and
rebuilt from the recovered submovements. Right: velocity along x and y with the three
submovements and their sum.

![One 2D movement decomposed into three submovements](examples/figures/01_single_movement.png)

**A 10 s recording** (`02_long_recording.py`), decomposed with a sliding 3 s window without
telling it how many submovements there are. All nine are found; the one that starts on a window
boundary (5.6 s) comes back 20 ms late and 30 ms short.

![A 10 s recording decomposed with the sliding window](examples/figures/02_long_recording.png)

**One half cycle of a rhythmic movement** (`03_half_cycle.py`) fitted with one to four
submovements. One bell already explains 97.7 % of a half sine; more bells lower the error by
splitting the stroke and, from three on, by cancelling each other.

![A half cycle fitted with 1 to 4 submovements](examples/figures/03_half_cycle.png)

## Before trusting a result

Three things to know:

1. **Use more restarts than the default.** `fitting_constraints={"numRestarts": 200}` finds the
   best fit far more reliably than the inherited default of 20, and is still fast.
2. **Open the y range.** The default `y_rng=(0.1, 5.0)` only allows submovements towards
   positive y; pass `y_rng=(-5.0, 5.0)` for general data.
3. **Read the limitations page.** Overlapping submovements in different directions are fitted
   with a bias in 2D/3D, and the windowed mode distorts submovements that cross a window
   boundary.

## What is in the package

| | |
|---|---|
| `decompose_1d`, `decompose_2d`, `decompose_3d` | fit one movement or window |
| `decompose_1d_windows`, `decompose_2d_windows`, `decompose_3d_windows` | sliding-window decomposition of long recordings |
| `MinimumJerkObjective`, `calculate_error_mj_*` | the cost function and its exact gradient |
| `minimum_jerk_*`, `reconstruct_velocity`, `submovement_velocities` | the minimum-jerk model |
| `prepare_submovement_kinematics`, `calculate_overlap`, `calculate_relative_onset` | positions and summary metrics of a decomposition |
| `submov.plotting` | plots of trajectories and decompositions |
| `load_tablet_csv_directory` | loader for pen-tablet CSV trials |
| `submov.compat` | the old `movement_decompose_2d` names |

## How good and how fast

Measured on synthetic movements with known submovements and against the scripts this package
replaces (details and figures in `docs/validation.md`):

* The cost function is unchanged: largest relative difference from the old code 1.8 × 10⁻¹⁵
  over 5,000 random evaluations.
* Fits are 4× to 72× faster (40× over the benchmark set) and reach the same or a lower cost.
* A single submovement is recovered in 98–100 % of movements. With several overlapping
  submovements the default 20 restarts miss the best fit in 8–39 % of 2D/3D movements; 200
  restarts bring that to 0–5 %.
* Windowed decomposition of clean 2D recordings finds 93 % of the true submovements, and 96 %
  of those it reports are real (80 % and 86 % in 1D).

## Documentation

The pages are in `docs/`: getting started, how it works, validation and benchmarks, known
limitations, migration from the old scripts and the API reference. To browse them locally
from a checkout:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Development

```bash
pip install -e ".[dev]"
pytest                    # 540+ tests and doctests, 100 % line and branch coverage (about 2 minutes)
pytest -m "not slow"      # skips the longest statistical checks
ruff check . && ruff format --check .
mkdocs build --strict
```

## Origin and licence

The method and the original code come from the
[submovements toolbox](https://github.com/JasonFriedman/submovements) by Jason Friedman.
`submov` is distributed under the GNU General Public License v3; see `LICENSE` and
`NOTICE.md`.
