"""Fit one half cycle of a rhythmic movement with 1, 2, 3 and 4 submovements and compare the errors.

A half cycle is one stroke of a sinusoidal back-and-forth movement, so its velocity is a half
sine: close to a minimum-jerk bell, but not identical.

Run:  python examples/03_half_cycle.py                (add --no-show to only save the figure)
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import finish

from submov import decompose_1d, reconstruct_velocity, submovement_velocities

duration, distance = 1.0, 1.0  # seconds, position units
time = np.arange(0.0, duration + 0.0025, 0.005)
velocity = distance * np.pi / (2 * duration) * np.sin(np.pi * time / duration)

errors, parameters, _ = decompose_1d(
    time,
    velocity,
    num_submovements=[1, 2, 3, 4],
    fitting_constraints={"numRestarts": 200},
    seed=0,
)

print(" n   error    distance covered")
for count, error, flat in zip((1, 2, 3, 4), errors, parameters, strict=True):
    print(f" {count}   {100 * error:5.2f} %   {100 * flat.reshape(-1, 3)[:, 2].sum() / distance:5.1f} %")

figure, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
for count, axis, error, flat in zip((1, 2, 3, 4), axes, errors, parameters, strict=True):
    found = flat.reshape(-1, 3)
    axis.plot(time, velocity, color="0.25", linewidth=2.5, label="Half cycle")
    for index, bell in enumerate(submovement_velocities(found, time, 1)):
        axis.plot(time, bell[:, 0], color="tab:blue", linewidth=1, label="Submovements" if index == 0 else None)
    axis.plot(time, reconstruct_velocity(found, time, 1), color="tab:orange", linestyle="--", label="Their sum")
    axis.axhline(0.0, color="0.6", linewidth=0.6)
    axis.set_title(f"n = {count}: error {100 * error:.2f} %")
    axis.set_xlabel("time (s)")
axes[0].set_ylabel("velocity")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[0].set_ylim(-1.3, 3.2)

figure.tight_layout()
finish(figure, "03_half_cycle", __doc__)
