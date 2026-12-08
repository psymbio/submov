# Getting started

## Install

```bash
pip install submov
```

Python 3.10 or newer, with NumPy, SciPy and Matplotlib (installed automatically).

## What you need

A velocity trace sampled at a constant rate:

* `time` — 1D array of sample times in seconds;
* `vel` — velocity, shape `(n,)` for 1D data, `(n, 2)` for 2D, `(n, 3)` for 3D.

If you have positions, differentiate them first (and low-pass filter if they are noisy);
[`load_tablet_csv_directory`](api/io.md) shows one way of doing this.

## One movement, known number of submovements

```python
import numpy as np
from submov import decompose_2d, reconstruct_velocity

# a synthetic movement made of two submovements: [onset, duration, Ax, Ay] each
truth = [0.10, 0.50, 1.0, 0.5,
         0.70, 0.60, -0.5, 0.8]
time = np.arange(0.0, 1.5, 0.005)
vel = reconstruct_velocity(truth, time, dimensions=2)

error, parameters, fit = decompose_2d(time, vel, num_submovements=2, seed=0)
print(parameters.reshape(-1, 4).round(3))
# [[ 0.1  0.5  1.   0.5]
#  [ 0.7  0.6 -0.5  0.8]]
```

* `error` is the cost of the fit: 0 is perfect, 1 means the submovements explain nothing.
* `parameters` is a flat vector, one `[t0, D, Ax, Ay]` block per submovement, sorted by onset.
* `fit` is the summed velocity of the fitted submovements.

!!! warning "Time must start at zero"
    `decompose_1d/2d/3d` search for onsets between 0 and the end of the window, so pass
    `time - time[0]`. The windowed functions below do this for you.

!!! warning "The default y range is positive only"
    In 2D and 3D the default `y_rng=(0.1, 5.0)` only allows submovements that move *towards
    positive y*, by at least 0.1. Unless your task guarantees that, pass `y_rng=(-5.0, 5.0)`.
    Amplitude ranges are in the units of your position data; adapt them if you do not work in
    metres (the defaults allow ±5 units).

## Unknown number of submovements

Pass several counts and choose afterwards:

```python
errors, parameters, fits = decompose_2d(time, vel, num_submovements=[1, 2, 3, 4], seed=0)
best = next(i for i, e in enumerate(errors) if e <= 0.02)   # smallest count that fits well
print(len(parameters[best]) // 4, "submovements")
```

## A long recording

```python
from submov import decompose_2d_windows

_, _, _, result = decompose_2d_windows(time, vel, window_size=3.0, seed=0)

result["t0s"], result["Ds"]          # onset and duration of every submovement
result["Axs"], result["Ays"]         # amplitudes
result["reconstructedVelocity"]      # (n, 2) summed velocity
```

See [Long recordings](api/windows.md) for how windows are moved and how the number of
submovements is chosen in each one.

## Plot the result

```python
import matplotlib.pyplot as plt
from submov.plotting import plot_decomposition

plot_decomposition(time, vel, parameters[best])
plt.show()
```

![Example decomposition](img/example_fit.png)

## Runnable examples

The repository's `examples/` folder has three scripts that each build a movement with a known
answer, decompose it, print the result and save a figure: a single 2D movement, a long
recording, and one half cycle fitted with one to four submovements.

## Get reproducible, reliable fits

The optimiser starts from random points, so two runs can differ. Two settings matter:

```python
error, parameters, fit = decompose_2d(
    time, vel, num_submovements=3,
    seed=0,                                        # same starting points every run
    fitting_constraints={"numRestarts": 200},      # more starts: better chance of the best fit
)
```

The default of 20 restarts is inherited from the original scripts. The
[validation page](validation.md) shows how often 20 is enough and why a few hundred is a
safer choice now that each one is cheap.

## Tune the constraints

```python
constraints = {
    "minDuration": 0.1,          # seconds
    "maxDuration": 1.5,
    "minOnsetSpacing": 0.1,
    "numRestarts": 100,
    "pairCancellationPenaltyWeight": 0.5,   # discourage large submovements that cancel out
}
decompose_1d(time, vel_x, num_submovements=3, fitting_constraints=constraints, seed=0)
```

All keys are listed in [Constraints](api/constraints.md).

## Summaries

```python
from submov import calculate_overlap, calculate_relative_onset

overlap_matrix, mean_overlap = calculate_overlap(result["t0s"], result["Ds"])
intervals = calculate_relative_onset(np.sort(result["t0s"]))
```
