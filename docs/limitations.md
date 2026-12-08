# Known limitations

These are properties of the method as inherited from the original implementation. They are
kept in this release so that results stay comparable with earlier analyses; each one is
measured in [Validation](validation.md) or pinned by a test, so a future change will be
deliberate and visible.

## The search is random and can miss the best fit

The cost has many local minima. With the default 20 restarts the best optimum is missed in
8–39 % of clean 2D/3D movements with two to four overlapping submovements, and more often in
1D. **Raise `numRestarts` to 100–200** (cheap with the analytic gradient) and pass `seed=`
so that a result can be reproduced. Even a single submovement can be missed by a single
start, because a starting bell that does not touch the movement has a zero gradient.

## Overlapping submovements in different directions are biased (2D, 3D)

The cost compares measured speed with the *sum* of submovement speeds. For overlapping
submovements that point in different directions the true parameters are therefore not the
minimum: at 50 % overlap and 90° the best fit is off by about 26 ms in onset and 6 % in
amplitude, and by about 100 ms and 21 % for a reversal. 1D decompositions, non-overlapping
submovements and submovements in the same direction are not affected.

## The default y range is positive only

`y_rng=(0.1, 5.0)` forces every 2D/3D submovement to move at least 0.1 units towards
positive y. A movement towards negative y cannot be fitted, and a recording with no movement
is fitted with a 0.1-unit submovement. Pass `y_rng=(-5.0, 5.0)` unless your task guarantees
forward movement. All amplitude ranges are in the units of your data.

## Submovements that cross a window boundary

In the windowed functions a submovement that is still running at the end of a window is
fitted to truncated data, and the next window starts at the onset estimated from that
truncated fit. If the estimate is late, the refit never sees the rising part. Example
(3 s windows, one 0.8 s submovement of amplitude −1):

| True onset | Recovered onset | Recovered duration | Recovered amplitude |
|---|---|---|---|
| 2.1 s (ends before the boundary) | 2.10 s | 0.80 s | −1.00 |
| 2.3 s | 2.31 s | 0.78 s | −0.99 |
| 2.5 s | 2.56 s | 0.71 s | −0.93 |
| 2.7 s | 2.79 s | 0.66 s | −0.89 |
| 2.8 s | 3.00 s | 0.32 s | −0.44 |
| 2.9 s | 3.00 s | 0.64 s | −0.88 |

A submovement that starts in the last 0.167 s of a window (`minOnsetSpacing`) cannot be
detected there at all and is cut at the boundary. In the long-recording study about 4 % of
the submovements found had an onset more than 50 ms late for this reason.

## The number of submovements is chosen by fixed thresholds

In each window the smallest candidate count whose cost is at most 0.05 is accepted (0.1 as a
fallback). A small or slow submovement next to large ones can be left out because the fit
without it is already below 5 %; on noisy data (cost of a correct fit above 5 %) the rule
asks for more submovements than there are. `criteria` raises the first threshold but cannot
lower it.

## Zero-amplitude submovements

When a window contains less movement than the count being fitted, the surplus submovements
are returned with an amplitude of practically zero (or, with the default `y_rng`, exactly
0.1 in y). This also happens in the short leftover windows at the end of a recording. Filter
on amplitude before counting submovements.

## Requirements on the data

* `time` must be evenly sampled. The sampling interval is taken from the first two samples.
* A gap in `time` longer than the window stops a windowed decomposition at the gap without
  an error.
* `decompose_1d/2d/3d` expect `time` to start at 0.
* The fit returned by `decompose_*` is longer than the input when a fitted submovement ends
  after the last sample.
* In the windowed functions a submovement that ends exactly on the last sample of a window is
  accepted or deferred depending on rounding in the last digit of its onset. Leave some rest
  after the last movement of a recording.

## What has not been tested

Validation used synthetic minimum-jerk movements. Recovery on real recordings, where
submovements are not exactly minimum-jerk, has not been assessed here, and no comparison
with the MATLAB toolbox was run.
