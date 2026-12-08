"""Decompose one 2D movement into three submovements and plot the result.

Run:  python examples/01_single_movement.py            (add --no-show to only save the figure)
"""

import matplotlib.pyplot as plt
import numpy as np
from _common import finish

from submov import decompose_2d, prepare_submovement_kinematics, reconstruct_velocity
from submov.plotting import plot_decomposition

# --- a movement with a known answer: one row per submovement, [onset, duration, Ax, Ay] --------
truth = np.array(
    [
        [0.15, 0.60, 1.0, 0.6],
        [0.60, 0.70, -0.8, 0.9],
        [1.45, 0.50, 0.6, 0.4],
    ]
)
time = np.arange(0.0, 2.2, 0.005)  # 200 Hz, starting at 0
velocity = reconstruct_velocity(truth, time, dimensions=2)
velocity += np.random.default_rng(1).normal(0.0, 0.02, velocity.shape)  # a little measurement noise

# --- decompose ------------------------------------------------------------------------------
error, parameters, fit = decompose_2d(
    time,
    velocity,
    num_submovements=3,
    y_rng=(-5.0, 5.0),  # the default only allows positive y amplitudes
    fitting_constraints={"numRestarts": 200},  # more random starts than the default 20
    seed=0,  # same result every run
)
found = parameters.reshape(-1, 4)

print(f"fitting error: {100 * error:.2f} %")
print("            onset  duration      Ax      Ay")
for true_row, found_row in zip(truth, found, strict=True):
    print("true     ", "  ".join(f"{value:6.3f}" for value in true_row))
    print("recovered", "  ".join(f"{value:6.3f}" for value in found_row))

# --- plot -----------------------------------------------------------------------------------
figure = plt.figure(figsize=(11, 4.6))
grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.5])
path_axes = figure.add_subplot(grid[:, 0])
velocity_axes = [figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, 1])]

# left: the path of the hand, measured (integrated velocity) and rebuilt from the submovements
measured_path = np.cumsum(velocity, axis=0) * (time[1] - time[0])
kinematics = prepare_submovement_kinematics(found, 2, time)
path_axes.plot(measured_path[:, 0], measured_path[:, 1], color="0.25", linewidth=2.5, label="Measured path")
path_axes.plot(*kinematics["sumPos"].T, color="tab:orange", linestyle="--", label="Rebuilt from submovements")
path_axes.plot(*kinematics["starts"].T, "o", color="tab:blue", label="Submovement starts")
path_axes.set(xlabel="x", ylabel="y", title="Path")
path_axes.set_aspect("equal", adjustable="datalim")
path_axes.legend(frameon=False, fontsize=8)

# right: velocity along x and y with the three submovements
plot_decomposition(time, velocity, found, axes=velocity_axes)
velocity_axes[0].set_title(f"Velocity (fitting error {100 * error:.2f} %)")
velocity_axes[0].tick_params(labelbottom=False)

figure.tight_layout()
finish(figure, "01_single_movement", __doc__)
