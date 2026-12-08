"""Decompose a 10 s recording with the sliding window, without knowing how many submovements it has.

Run:  python examples/02_long_recording.py            (add --no-show to only save the figure)
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import finish

from submov import decompose_1d_windows, reconstruct_velocity
from submov.plotting import plot_decomposition

# --- a recording with a known answer: [onset, duration, amplitude] per submovement --------------
truth = np.array(
    [
        [0.40, 0.60, 1.0],
        [1.10, 0.50, 0.6],
        [2.00, 0.70, -1.2],
        [3.30, 0.60, 0.8],
        [4.50, 0.80, -0.5],
        [5.60, 0.50, 0.9],
        [6.30, 0.60, -0.7],
        [7.60, 0.70, 1.1],
        [8.70, 0.50, -0.6],
    ]
)
time = np.arange(0.0, 10.0, 0.01)  # 100 Hz
velocity = reconstruct_velocity(truth, time, dimensions=1)
velocity += np.random.default_rng(2).normal(0.0, 0.02, velocity.shape)

# --- decompose: 3 s windows, 1 to 4 submovements tried in each --------------------------------
_, _, _, result = decompose_1d_windows(
    time,
    velocity,
    window_size=3.0,
    fitting_constraints={"numRestarts": 200},
    seed=0,
)
found = np.column_stack([result["t0s"], result["Ds"], result["As"]])
found = found[np.abs(found[:, 2]) > 0.02]  # windows with spare capacity return zero-amplitude fillers
found = found[np.argsort(found[:, 0])]

residual = result["reconstructedVelocity"] - velocity
print(f"{len(found)} submovements found ({len(truth)} in the recording)")
print(f"unexplained signal: {100 * np.sum(residual**2) / np.sum(velocity**2):.1f} %")
print(" onset  duration  amplitude")
for row in found:
    print("  ".join(f"{value:6.2f}" for value in row))

# --- plot -----------------------------------------------------------------------------------
figure, (top, bottom) = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
plot_decomposition(time, velocity, found, axes=[top])
top.set_xlabel("")
top.set_title(f"Windowed decomposition: {len(found)} submovements found, {len(truth)} true")
for start in result["startwindows"][1:]:
    top.axvline(start, color="0.6", linestyle=":", linewidth=0.8)

# bottom: when each submovement starts and ends, true against recovered
bottom.hlines(np.ones(len(truth)), truth[:, 0], truth[:, 0] + truth[:, 1], color="0.5", linewidth=6)
bottom.hlines(np.zeros(len(found)), found[:, 0], found[:, 0] + found[:, 1], color="tab:blue", linewidth=6)
bottom.set_yticks([0, 1], ["recovered", "true"])
bottom.set_ylim(-0.7, 1.7)
bottom.set_xlabel("time (s)   (dotted lines: window starts)")

figure.tight_layout()
finish(figure, "02_long_recording", __doc__)
