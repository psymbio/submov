# How it works

## The model

A *submovement* is a straight point-to-point movement with a minimum-jerk time course. It has
an onset $t_0$, a duration $D$ and one amplitude $A_k$ per axis. With
$\tau = (t - t_0)/D$, its velocity along axis $k$ is

$$
v_k(t) = \frac{A_k}{D}\,\bigl(30\tau^2 - 60\tau^3 + 30\tau^4\bigr), \qquad 0 \le \tau \le 1,
$$

and zero otherwise: a symmetric bell whose area is $A_k$ and whose peak is $1.875\,A_k/D$.
A movement is modelled as the sum of $N$ such bells, i.e. $N\,(d+2)$ numbers in $d$ dimensions.

## The cost

For measured velocity $v$ and model velocity $p$ (the sum of the bells) the cost is

$$
E = \frac{\sum_t \Bigl[\sum_k \bigl(p_k(t) - v_k(t)\bigr)^2 + \bigl(p_s(t) - \lVert v(t)\rVert\bigr)^2\Bigr]}
         {\sum_t \Bigl[\sum_k v_k(t)^2 + \lVert v(t)\rVert^2\Bigr]}
$$

In 1D only the axis term is present. In 2D and 3D the second term compares the measured
*speed* with $p_s$, the **sum of the speeds of the individual submovements**. $E = 0$ is a
perfect fit and $E = 1$ is what a model with no movement scores.

Two details are inherited from the original implementation and kept on purpose, so that results
stay comparable with earlier analyses:

* **The speed term penalises submovements that work against each other.** When overlapping
  submovements point in different directions, the sum of their speeds is larger than the speed
  of the summed movement, so the cost is not zero even at the true parameters. This keeps the
  optimiser away from pairs of large opposing submovements, at the price of a bias; see
  [Known limitations](limitations.md).
* **Movement after the last sample is penalised.** If a candidate submovement ends after the
  data do, the time base is extended with zero-velocity samples up to the end of that
  submovement before the cost is computed.

An optional *pair-cancellation penalty* can be added (off by default), see
[Constraints](api/constraints.md).

## The search

The cost has many local minima, so the fit is repeated from `numRestarts` random starting
points (20 by default) and the best result is kept. Each run is a bounded quasi-Newton
optimisation (L-BFGS-B). Bounds per submovement:

| Parameter | Lower | Upper |
|---|---|---|
| onset of submovement $i$ (0-based) | $i \times$ `minOnsetSpacing` | window end − `minOnsetSpacing` |
| duration | `minDuration` | `maxDuration` |
| amplitudes | from `a_rng` / `x_rng`, `y_rng`, `z_rng` | |

`submov` gives the optimiser the exact gradient of the cost. The original code let SciPy
estimate it by finite differences, which costs one extra cost evaluation per parameter at
every step; the analytic gradient is the main reason for the [speed-up](validation.md#speed).

## Long recordings

[`decompose_*_windows`](api/windows.md) slide a window (3 s by default) along the recording.
In each window the velocity of already accepted, still running submovements is subtracted,
every candidate count is fitted, and one count is chosen: the first whose cost is at or below
`criteria`, else the first at or below 0.05, else the first below 0.1, else the one with the
lowest cost. Submovements that end inside the window are accepted; if some end later, the next
window starts at the earliest of their onsets so they are fitted again with more data.

## Reading the output

* A cost of a few percent on real data is typical; on noise-free synthetic data a correct fit
  reaches $10^{-6}$ or less in 1D.
* Submovements with an amplitude of practically zero can be returned when a window contains
  less movement than the number of submovements fitted. Filter on amplitude before counting.
* The fit returned by `decompose_*` can be longer than the input if a fitted submovement ends
  after the last sample.
