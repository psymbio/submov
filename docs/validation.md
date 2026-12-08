# Validation and benchmarks

Everything on this page is produced by the scripts in `benchmarks/` and can be regenerated
(see [Contributing](contributing.md)). The numbers were measured with Python 3.13, NumPy 2.5
and SciPy 1.18 on two x86-64 cores.

Three questions are answered:

1. [Does the package compute the same thing as the code it replaces?](#equivalence)
2. [How much faster is it?](#speed)
3. [Are the submovements it returns the right ones?](#recovery)

## Same results as the original code { #equivalence }

The pre-release modules are frozen in `tests/legacy_reference/` and compared with the package
at three levels.

![Equivalence](img/equivalence.png)

**The cost function is the same** (left). 5,000 random parameter sets in 1D, 2D and 3D, with
one to five submovements, with and without the pair-cancellation penalty, 3,511 of them with a
submovement running past the end of the data: the largest relative difference between the old
and the new cost is 1.8 × 10⁻¹⁵, the largest difference in reconstructed velocity
2.7 × 10⁻¹³. The model functions (`minimum_jerk_*`) and `prepare_submovement_kinematics` are
bit-for-bit identical.

**The optimiser is set up the same way.** Given the same NumPy seed it receives the same random
starting points, the same bounds and the same iteration limits (checked in
`tests/test_legacy_equivalence.py` by intercepting the calls to SciPy).

**A single optimiser run usually ends in the same optimum** (middle). The only algorithmic
change is the gradient: exact instead of estimated by finite differences. From 960 identical
starting points (12 problem sizes × 4 movements × 20 starts), the two versions stop at the
same cost in 858 runs (89 %); in 72 (8 %) `submov` stops lower and in 30 (3 %) the original
does. The landscape has many local minima and a run that starts between two basins can fall
either way. The same comparison with `gradient="finite-difference"` gives 861 / 67 / 32, so
most of these differences already arise from rounding-level differences in how the cost is
evaluated, which perturb a finite-difference gradient, rather than from the analytic gradient
as such.

**A full fit is equal or better** (right). Over 60 movements fitted with the default 20
restarts from the same seed, 52 fits end at the same cost, 8 are lower with `submov` and none
is lower with the original code.

!!! note "What 'equivalent' means here"
    The quantity being minimised is identical and so is the search procedure. Individual
    fits are not bit-for-bit identical: an optimiser that follows a more accurate gradient
    takes slightly different steps. Where the two versions differ, they have found different
    local minima of the same cost, and the released version finds the lower one more often.
    Use `gradient="finite-difference"` to run the search the old way.

## Speed { #speed }

Median time of one fit with the default 20 restarts on a 3 s window sampled at 200 Hz (five
movements per cell, same starting points for both versions), and of a windowed decomposition
of a 12 s recording sampled at 100 Hz:

--8<-- "docs/tables/speed.md"

![Speed](img/speed.png)

The whole benchmark (60 fits) takes 305 s with the original code and 7.6 s with `submov`: 40×.
Two changes contribute. Evaluating all submovements at once instead of in a Python loop
makes fits 1.5–6× faster on its own ("vectorised cost only" in the figure). Supplying the
exact gradient removes the extra cost evaluations that finite differences need for every
parameter at every step: the median optimiser run needs 40 evaluations instead of 405.

## Are the submovements right? { #recovery }

Tested on synthetic movements built from known minimum-jerk submovements, so the right answer
is known. Unless stated otherwise the movements are noise-free, 3 s long, sampled at 200 Hz,
with onsets at least 0.2 s apart, durations of 0.3–0.9 s, amplitudes of 0.3–2 per axis, and
are fitted with the default constraints and the correct number of submovements.

### What a good fit looks like

![Single-window fits](img/single_window_fits.png)

### How often the search finds the best fit

For each of 60 movements per cell, 200 independent optimiser runs were made, plus one run
started at the true parameters as a reference. From these, the chance that a fit with *n*
restarts succeeds follows exactly.

![Recovery against number of restarts](img/recovery_vs_restarts.png)

--8<-- "docs/tables/restarts.md"

*Best optimum found*: the fit reaches the lowest cost seen in any of the 201 runs (within
1 %). *Fit matches truth*: every onset within 20 ms, every duration within 40 ms and every
amplitude within 0.05 of the true value.

What this shows:

* **A single submovement is recovered** in 98–100 % of movements with 20 restarts and in all
  of them with 100.
* **With the default 20 restarts the search often stops short of the best fit** once there
  are two or more submovements: in 13–39 % of 2D movements, 8–32 % of 3D movements and
  29–85 % of 1D movements. One axis constrains the fit less than two or three, so 1D is the
  hardest case.
* **More restarts fix most of this in 2D and 3D** (95–100 % with 200 restarts). Ten times
  more restarts cost ten times the `submov` time in the table above, which is still about the
  same as, or much less than, 20 restarts took with the original code once there are two or
  more submovements (two 1D submovements: 0.28 s against 0.23 s; four 3D submovements: 3.6 s
  against 25.9 s). In 1D, three or four overlapping submovements remain unreliable even with
  200 restarts (85 % and 67 %).
* **In 2D and 3D the best fit is not always the truth.** The lower row levels off below
  100 % however many restarts are used: with three or four overlapping submovements only
  43–73 % of the best fits match the true parameters. This is a property of the cost function,
  measured in the next section.

### Bias for overlapping submovements in 2D and 3D

The 2D/3D cost compares the measured speed with the *sum* of the submovements' speeds. For two
overlapping submovements that point in different directions these are not equal, so the cost
is lowest slightly away from the truth. Two unit-amplitude submovements of 0.6 s, optimised
starting from the true parameters:

![Bias against angle](img/direction_bias.png)

At 50 % overlap the onset error is 5 ms at 45°, 26 ms at 90° and 97 ms for a full reversal
(180°), with amplitude errors of 1 %, 6 % and 21 %. With 25 % overlap the errors are at most
18 ms and 3 %. With 75 % overlap and nearly opposite directions an optimisation started at
the truth ends several hundred milliseconds away: the true decomposition is not near any
optimum of the cost. Submovements in the same direction (0°), submovements that do
not overlap, and all 1D decompositions are unaffected.

### Noise

The same movements with white Gaussian noise added to every velocity sample (standard
deviation given as a fraction of the movement's peak speed), 40 movements per cell, 200
restarts:

![Noise robustness](img/noise_robustness.png)

"Within tolerance" here means every onset within 30 ms, every duration within 60 ms and every
amplitude within 0.1.

* Up to noise of 5 % of peak speed little changes: the median onset error is at most 10 ms,
  the median duration error at most 17 ms, and 82–90 % of fits are within tolerance (82–98 %
  without noise).
* At 10 % the 2D fits degrade clearly (60 % and 40 % within tolerance) and at 20 % they are
  unusable (8 % and 0 %); 1D holds up better (88 % and 52 %). A likely reason is the speed term
  of the 2D cost: the speed of a noisy signal is biased upwards, and the fit follows that bias.
* The cost of a correct fit rises with noise: its median is 0.02–0.04 at 5 % noise and
  0.09–0.14 at 10 %. The windowed functions accept a fit at 0.05, so on data this noisy they
  will keep trying larger numbers of submovements.

This is white noise at the sampling rate, which is harsher than a low-pass filtered recording
with the same noise amplitude; filter the data before decomposing them.

### One half cycle of a rhythmic movement

A half cycle is one stroke of a sinusoidal back-and-forth movement, from one reversal to the
next: its velocity is a half sine. That is close to a minimum-jerk bell but not identical, so
the fitting error is small, non-zero and known. A 1 s half cycle fitted with one to four
submovements (default constraints, 200 restarts):

![Half cycle fitted with 1 to 4 submovements](img/half_cycle.png)

| Submovements | Error, 1D | Error, 2D and 3D | Distance covered | What the fit does |
|---|---|---|---|---|
| 1 | 2.30 % | 2.30 % | 92 % | one bell held at `maxDuration` = 1 s |
| 2 | 0.30 % | 0.30 % | 98 % | two equal bells overlapping by 0.37 s |
| 3 | 0.07 % | 0.09–0.13 % | 99 % | 1D: a large bell and a negative one that cancels part of it |
| 4 | 0.04–0.06 % | 0.06–0.08 % | 99 % | more of the same |

* The errors do not depend on amplitude, direction or sampling rate. For one and two
  submovements every run gives the same value; for three and four the result depends on the
  random starts (in 2D/3D most runs with three end at 0.13 %, a few find 0.09 %).
* With the duration free (`maxDuration` above the half-cycle duration) the best single bell is
  4 % longer than the half cycle, covers 94 % of the distance and has an error of 1.78 %.
* A half cycle longer than `maxDuration` cannot be one submovement: at 1.5 s with the default
  limit of 1 s the single-submovement error is 20 %.
* Every count is below the 5 % acceptance threshold, so the windowed functions report **one**
  submovement per half cycle. Asking for more lowers the error by splitting the stroke, and
  from three on (in 1D) by adding submovements that cancel each other; a lower error here does
  not mean a truer decomposition.

These numbers are pinned in `tests/test_half_cycle.py`.

### Long recordings

Twenty 12 s recordings per condition, each a train of about 13 partly overlapping submovements
(onsets 0.4–1.3 s apart), decomposed with `decompose_1d_windows` / `decompose_2d_windows` and
their defaults. Here the number of submovements is *not* given. A reported submovement counts
as found when its onset is within 100 ms of a true one.

![Windowed decomposition example](img/windows_example.png)

![Windowed accuracy](img/windows_accuracy.png)

* In 2D, 93 % of the true submovements are found and 96 % of the reported ones are real with
  the default 20 restarts (94 % and 97 % with 200). In 1D the figures are 80 % and 86 %
  (87 % and 90 % with 200 restarts).
* For the submovements that are found, the parameters are usually exact: the median onset and
  duration errors are below 1 ms, and 90 % of onsets are within 16 ms. About 4 % of them (18
  of 472 with 200 restarts) have an onset error above 50 ms: every one of these onsets is
  late and all but one of the durations are too short, the signature of a submovement that
  crosses a window boundary (see [Known limitations](limitations.md)).
* The example shows the two typical failures: a slow submovement between two large ones is
  left out because the fit without it already meets the 5 % acceptance threshold (around
  2 s), and a submovement that starts just before a window boundary is distorted (around 6 s).

## Summary

| Question | Answer |
|---|---|
| Same cost function as before? | Yes, to rounding error (1.8 × 10⁻¹⁵). |
| Same fits as before? | Same or lower cost; 87 % identical, 13 % lower, none higher over 60 fits. |
| Faster? | 4× to 72× per fit, 40× over the benchmark, 14–42× for windowed decomposition. |
| One submovement recovered? | Yes: 98–100 % with 20 restarts, 100 % with 100. |
| Several submovements recovered with defaults? | Often, not reliably; use `numRestarts` of 100–200. |
| Anything restarts cannot fix? | Bias for overlapping, differently directed submovements in 2D/3D; submovements crossing a window boundary; missed slow submovements in windowed mode; three or more overlapping submovements in 1D. |
