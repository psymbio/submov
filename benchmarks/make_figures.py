"""Draw the validation figures in ``docs/img`` from ``benchmarks/results/*.json``.

Run:  python benchmarks/make_figures.py
"""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import random_sequence  # noqa: E402

import submov  # noqa: E402
from submov import reconstruct_velocity, submovement_velocities  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "img"

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


def load(name):
    return json.loads((RESULTS / name).read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.plot([x], [y], "o", color=color, markersize=4, clip_on=False)


# ----------------------------------------------------------------------------------------------
# examples
# ----------------------------------------------------------------------------------------------
def draw_fit(ax, time, measured, truth, estimate, axis, dimensions, show_truth=True):
    ax.plot(time, measured, color=INK, linewidth=2.6, label="Measured velocity")
    if show_truth:
        for i, row in enumerate(submovement_velocities(truth, time, dimensions)):
            active = (time >= truth[i, 0]) & (time <= truth[i, 0] + truth[i, 1])
            ax.fill_between(
                time[active],
                row[active, axis],
                color=MUTED,
                alpha=0.18,
                linewidth=0,
                label="True submovements" if i == 0 else None,
            )
    for i, row in enumerate(submovement_velocities(estimate, time, dimensions)):
        active = (time >= estimate[i, 0]) & (time <= estimate[i, 0] + estimate[i, 1])
        ax.plot(
            time[active],
            row[active, axis],
            color=BLUE,
            linewidth=1.4,
            label="Recovered submovements" if i == 0 else None,
        )
        if not show_truth:
            ax.fill_between(time[active], row[active, axis], color=BLUE, alpha=0.15, linewidth=0)
    total = reconstruct_velocity(estimate, time, dimensions).reshape(time.size, -1)[:, axis]
    ax.plot(time, total, color=ORANGE, linewidth=1.4, linestyle=(0, (4, 2)), label="Their sum")
    ax.axhline(0, color=MUTED, linewidth=0.6)


def figure_example_fit():
    """The quick-start example: two 2D submovements."""
    truth = np.array([[0.10, 0.50, 1.0, 0.5], [0.70, 0.60, -0.5, 0.8]])
    time = np.arange(0.0, 1.5, 0.005)
    velocity = reconstruct_velocity(truth, time, 2)
    _, parameters, _ = submov.decompose_2d(time, velocity, num_submovements=2, seed=0)
    estimate = parameters.reshape(-1, 4)
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    for axis, ax in enumerate(axes):
        draw_fit(ax, time, velocity[:, axis], truth, estimate, axis, 2, show_truth=False)
        ax.set_ylabel(f"velocity {'xy'[axis]}")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("time (s)")
    save(fig, "example_fit.png")


def figure_single_window():
    """One clean movement per dimension, three submovements, 200 restarts."""
    truths = {
        1: np.array([[0.15, 0.60, 1.0], [0.55, 0.70, -0.8], [1.30, 0.50, 0.6]]),
        2: np.array([[0.15, 0.60, 1.0, 0.6], [0.60, 0.70, -0.8, 0.9], [1.45, 0.50, 0.6, 0.4]]),
        3: np.array([[0.15, 0.60, 1.0, 0.6, -0.5], [0.60, 0.70, -0.8, 0.9, 0.7], [1.45, 0.50, 0.6, 0.4, 0.9]]),
    }
    time = np.arange(0.0, 2.2, 0.005)
    function = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
    fig, axes = plt.subplots(3, 3, figsize=(11, 6.2), sharex=True)
    for column, d in enumerate((1, 2, 3)):
        truth = truths[d]
        velocity = reconstruct_velocity(truth, time, d).reshape(time.size, d)
        error, parameters, _ = function[d](
            time,
            velocity[:, 0] if d == 1 else velocity,
            num_submovements=3,
            fitting_constraints={"numRestarts": 200},
            seed=0,
        )
        estimate = parameters.reshape(-1, d + 2)
        worst = np.abs(estimate - truth).max(axis=0)
        for row in range(3):
            ax = axes[row, column]
            if row >= d:
                ax.set_axis_off()
                continue
            draw_fit(ax, time, velocity[:, row], truth, estimate, row, d)
            ax.set_ylabel(f"velocity {'xyz'[row]}" if d > 1 else "velocity")
            if row == d - 1:
                ax.set_xlabel("time (s)")
                ax.tick_params(labelbottom=True)
        axes[0, column].set_title(f"{d}D", pad=30)
        caption = axes[0, column].text(
            0.0,
            1.03,
            f"cost {error:.1e}; largest errors:\nonset {1000 * worst[0]:.0f} ms · duration {1000 * worst[1]:.0f} ms"
            f" · amplitude {worst[2:].max():.3f}",
            transform=axes[0, column].transAxes,
            fontsize=8,
            color=MUTED,
            va="bottom",
        )
        caption.set_in_layout(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.06, 0.08), fontsize=9)
    fig.tight_layout()
    save(fig, "single_window_fits.png")


def figure_windows_example():
    """A 12 s 2D recording decomposed with the sliding window."""
    time, velocity, truth = random_sequence(np.random.default_rng(302), 2)
    _, _, _, result = submov.decompose_2d_windows(time, velocity, fitting_constraints={"numRestarts": 200}, seed=0)
    estimate = np.column_stack([result["t0s"], result["Ds"], result["Axs"], result["Ays"]])
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.1]})
    for axis, ax in enumerate(axes[:2]):
        draw_fit(ax, time, velocity[:, axis], truth, estimate, axis, 2)
        ax.set_ylabel(f"velocity {'xy'[axis]}")
        for edge in result["startwindows"][1:]:
            ax.axvline(edge, color=MUTED, linewidth=0.8, linestyle=":")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8, bbox_to_anchor=(1.0, 1.28))
    ax = axes[2]
    ax.hlines(np.ones(len(truth)), truth[:, 0], truth[:, 0] + truth[:, 1], color=MUTED, linewidth=5, alpha=0.45)
    ax.hlines(
        np.zeros(len(estimate)), estimate[:, 0], estimate[:, 0] + estimate[:, 1], color=BLUE, linewidth=5, alpha=0.8
    )
    ax.plot(truth[:, 0], np.ones(len(truth)), "|", color=INK, markersize=12)
    ax.plot(estimate[:, 0], np.zeros(len(estimate)), "|", color=INK, markersize=12)
    ax.set_yticks([0, 1], ["recovered", "true"])
    ax.set_ylim(-0.7, 1.7)
    ax.grid(False)
    ax.set_xlabel("time (s)   (dotted lines: window starts; bars: onset to end of each submovement)")
    fig.tight_layout()
    save(fig, "windows_example.png")
    return dict(true=len(truth), found=len(estimate))


def half_cycle(direction, duration=1.0, amplitude=1.0, dt=0.005):
    """Velocity of one half cycle of a sinusoidal movement along ``direction``."""
    time = np.arange(0.0, duration + dt / 2, dt)
    speed = amplitude * np.pi / (2 * duration) * np.sin(np.pi * time / duration)
    direction = np.atleast_1d(np.asarray(direction, dtype=float))
    return time, speed if direction.size == 1 else speed[:, None] * direction[None, :]


def figure_half_cycle():
    """One half cycle (half-sine velocity, 1 s) fitted with 1 to 4 submovements."""
    directions = {1: [1.0], 2: [0.6, 0.8], 3: [0.48, 0.8, 0.36]}
    function = {1: submov.decompose_1d, 2: submov.decompose_2d, 3: submov.decompose_3d}
    results = {}
    for d in (1, 2, 3):
        time, velocity = half_cycle(directions[d])
        errors, parameters, _ = function[d](
            time, velocity, num_submovements=[1, 2, 3, 4], fitting_constraints={"numRestarts": 200}, seed=0
        )
        results[d] = (time, velocity, np.asarray(errors), [np.asarray(p).reshape(-1, d + 2) for p in parameters])

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
    time, velocity, errors, parameters = results[1]
    summary = {}
    for n, ax in zip((1, 2, 3, 4), axes[:4], strict=True):
        estimate = parameters[n - 1]
        ax.plot(time, velocity, color=INK, linewidth=2.6, label="Half cycle (measured)")
        for i, row in enumerate(submovement_velocities(estimate, time, 1)):
            ax.plot(time, row[:, 0], color=BLUE, linewidth=1.4, label="Submovements" if i == 0 else None)
            ax.fill_between(time, row[:, 0], color=BLUE, alpha=0.12, linewidth=0)
        ax.plot(
            time,
            reconstruct_velocity(estimate, time, 1),
            color=ORANGE,
            linewidth=1.4,
            linestyle=(0, (4, 2)),
            label="Their sum",
        )
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_title(f"n = {n}   error {100 * errors[n - 1]:.2f} %", fontsize=9)
        ax.set_xlabel("time (s)")
        ax.set_ylim(-1.3, 3.0)
    axes[0].set_ylabel("velocity")
    axes[0].legend(fontsize=7.5, loc="upper left")

    ax = axes[4]
    for d, color in zip((1, 2, 3), SERIES, strict=False):
        ax.plot(
            [1, 2, 3, 4],
            100 * results[d][2],
            color=color,
            marker="o",
            markersize=4,
            label=f"{d}D",
            linestyle="-" if d == 1 else (0, (3, 1.5)) if d == 2 else (0, (1, 1.5)),
        )
        residual = []
        for n in (1, 2, 3, 4):
            fit = reconstruct_velocity(results[d][3][n - 1], results[d][0], d)
            residual.append(float(np.max(np.abs(fit - results[d][1])) / np.max(np.abs(results[d][1]))))
        summary[f"{d}D"] = dict(
            errors=[round(float(e), 6) for e in results[d][2]],
            peak_residual=[round(r, 4) for r in residual],
            displacement=[round(float(np.linalg.norm(p[:, 2:].sum(axis=0))), 4) for p in results[d][3]],
            parameters=[np.round(p, 3).tolist() for p in results[d][3]],
        )
    ax.axhline(5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate(
        "windowed acceptance threshold (5 %)",
        (4, 5),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=MUTED,
    )
    ax.set_yscale("log")
    ax.set_ylim(0.03, 12)
    ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 10], ["0.05", "0.1", "0.3", "1", "3", "10"])
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("number of submovements n")
    ax.set_title("fitting error (%, log scale)", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "half_cycle.png")
    return summary


# ----------------------------------------------------------------------------------------------
# recovery
# ----------------------------------------------------------------------------------------------
def chance_of_success(successes: int, starts: int, n: int) -> float:
    """Chance that at least one of ``n`` starts drawn from ``starts`` is one of the ``successes``."""
    return 1.0 - comb(starts - successes, n) / comb(starts, n)


def restart_curves():
    records = load("recovery_restarts.json")
    counts = np.unique(np.round(np.logspace(0, np.log10(200), 40)).astype(int))
    curves = {}
    for d in (1, 2, 3):
        for k in (1, 2, 3, 4):
            rows = [r for r in records if r["dimensions"] == d and r["count"] == k]
            best, true = [], []
            for r in rows:
                costs = np.asarray(r["costs"])
                reference = min(costs.min(), r["cost_from_truth"])
                good = int(np.sum(costs <= reference * 1.01 + 1e-6))
                matched = int(np.sum(r["recovered"]))
                best.append([chance_of_success(good, costs.size, n) for n in counts])
                true.append([chance_of_success(matched, costs.size, n) for n in counts])
            curves[d, k] = dict(best=np.mean(best, axis=0), truth=np.mean(true, axis=0), movements=len(rows))
    return counts, curves


def figure_restarts():
    counts, curves = restart_curves()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for row, key in enumerate(("best", "truth")):
        for column, d in enumerate((1, 2, 3)):
            ax = axes[row, column]
            ax.axvline(20, color=MUTED, linewidth=0.8, linestyle=":")
            for k in (1, 2, 3, 4):
                ax.plot(counts, 100 * curves[d, k][key], color=SERIES[k - 1])
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 20, 100, 200], ["1", "5", "20", "100", "200"])
            ax.set_ylim(0, 103)
            ax.set_xlim(1, 200)
            if row == 0:
                ax.set_title(f"{d}D")
            else:
                ax.set_xlabel("number of restarts")
        axes[row, 0].set_ylabel(
            "movements where the best\noptimum was found (%)"
            if key == "best"
            else "movements where the fit\nmatches the truth (%)"
        )
    handles = [
        plt.Line2D([], [], color=SERIES[k - 1], label=f"{k} submovement{'s' if k > 1 else ''}") for k in (1, 2, 3, 4)
    ]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=0.8, linestyle=":", label="default (20 restarts)"))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "recovery_vs_restarts.png")
    table = {}
    for (d, k), c in curves.items():
        pick = {n: int(np.argmin(np.abs(counts - n))) for n in (20, 100, 200)}
        table[f"{d}D K={k}"] = {
            f"{key}@{n}": round(float(100 * c[key][i]), 0) for key in ("best", "truth") for n, i in pick.items()
        }
    return table


def figure_direction():
    records = load("recovery_direction.json")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharex=True)
    panels = [
        ("onset_error", "onset error (ms)", 1000.0),
        ("duration_error", "duration error (ms)", 1000.0),
        ("amplitude_error", "amplitude error (% of amplitude)", 100.0),
    ]
    for ax, (key, label, scale) in zip(axes, panels, strict=True):
        for color, overlap in zip(SERIES, (0.25, 0.5, 0.75), strict=False):
            rows = sorted((r for r in records if r["overlap"] == overlap), key=lambda r: r["angle"])
            x = [r["angle"] for r in rows]
            y = [scale * r[key] for r in rows]
            ax.plot(x, y, color=color)
            end_label(ax, x[-1], y[-1], f"{overlap:.0%} overlap", color)
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.set_xlim(0, 180)
        ax.set_ylim(0, None)
        ax.set_xlabel("angle between the two submovements (°)")
        ax.set_title(label, fontweight="normal", fontsize=9)
    fig.tight_layout()
    save(fig, "direction_bias.png")
    return {
        f"{r['overlap']}@{int(r['angle'])}": [round(1000 * r["onset_error"]), round(100 * r["amplitude_error"], 1)]
        for r in records
        if r["angle"] in (0, 45, 90, 180)
    }


def figure_noise():
    records = load("recovery_noise.json")
    cells = [(1, 2, "1D, 2 sub."), (2, 2, "2D, 2 sub."), (2, 3, "2D, 3 sub.")]
    levels = sorted({r["noise"] for r in records})
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharex=True)
    panels = [
        ("onset_error", "median onset error (ms)", 1000.0),
        ("duration_error", "median duration error (ms)", 1000.0),
        ("amplitude_error", "median amplitude error", 1.0),
    ]
    summary = {}
    for color, (d, k, name) in zip(SERIES, cells, strict=False):
        rows = {
            level: [r for r in records if r["noise"] == level and r["dimensions"] == d and r["count"] == k]
            for level in levels
        }
        for ax, (key, _, scale) in zip(axes[:3], panels, strict=False):
            y = [scale * np.median([r[key] for r in rows[level]]) for level in levels]
            ax.plot(100 * np.array(levels), y, color=color, marker="o", markersize=4)
        y = [100 * np.mean([r["recovered"] for r in rows[level]]) for level in levels]
        axes[3].plot(100 * np.array(levels), y, color=color, marker="o", markersize=4, label=name)
        summary[name] = {f"{int(100 * level)}%": round(y[i]) for i, level in enumerate(levels)}
    for ax, (_, label, _) in zip(axes[:3], panels, strict=False):
        ax.set_title(label, fontweight="normal", fontsize=9)
        ax.set_ylim(0, None)
    axes[3].set_title("fits within tolerance of the truth (%)", fontweight="normal", fontsize=9)
    axes[3].set_ylim(0, 103)
    axes[3].legend(fontsize=8, loc="lower left")
    for ax in axes:
        ax.set_xlabel("noise SD (% of peak speed)")
        ax.set_xticks([0, 5, 10, 20])
    fig.tight_layout()
    save(fig, "noise_robustness.png")
    return summary


def figure_windows_accuracy():
    records = load("recovery_windows.json")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    summary = {}
    width = 0.36
    for index, (key, title) in enumerate(
        (("recall", "true submovements found (%)"), ("precision", "reported submovements that are real (%)"))
    ):
        ax = axes[index]
        for offset, (restarts, color) in enumerate(((20, BLUE), (200, ORANGE))):
            values = [
                100 * np.mean([r[key] for r in records if r["dimensions"] == d and r["restarts"] == restarts])
                for d in (1, 2)
            ]
            bars = ax.bar(
                np.arange(2) + (offset - 0.5) * (width + 0.03), values, width, color=color, label=f"{restarts} restarts"
            )
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
            for d, value in zip((1, 2), values, strict=True):
                summary[f"{d}D {key} @{restarts}"] = round(value)
        ax.set_xticks([0, 1], ["1D", "2D"])
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, fontweight="normal", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper left", ncol=2)

    for ax, (column, label, scale) in zip(
        axes[2:], ((0, "onset error (ms)", 1000.0), (1, "duration error (ms)", 1000.0)), strict=True
    ):
        edges = np.linspace(-150, 150, 31)
        for d, color in ((1, BLUE), (2, ORANGE)):
            errors = []
            for r in records:
                if r["dimensions"] == d and r["restarts"] == 200 and r["matched"]:
                    matched = np.asarray(r["matched"])
                    half = matched.shape[1] // 2
                    errors.extend(scale * (matched[:, column] - matched[:, half + column]))
            errors = np.clip(np.asarray(errors), -149, 149)
            ax.hist(errors, bins=edges, histtype="step", color=color, linewidth=1.6, label=f"{d}D")
            summary[f"{d}D median |{label.split()[0]} error| ms @200"] = round(float(np.median(np.abs(errors))), 1)
            summary[f"{d}D share |{label.split()[0]} error| > 50 ms @200"] = round(
                float(np.mean(np.abs(errors) > 50)), 2
            )
        ax.set_title(
            f"{label}, matched submovements\n(200 restarts; recovered − true)", fontweight="normal", fontsize=9
        )
        ax.set_xlabel("ms")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "windows_accuracy.png")
    return summary


# ----------------------------------------------------------------------------------------------
# speed and equivalence
# ----------------------------------------------------------------------------------------------
def figure_speed():
    data = load("speed.json")
    fits = data["fits"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    labels = [
        ("time_legacy", "original code", INK),
        ("time_fd", "vectorised cost only", AQUA),
        ("time_analytic", "submov (analytic gradient)", BLUE),
    ]
    summary = {}
    for ax, d in zip(axes, (1, 2, 3), strict=True):
        medians = {}
        for key, name, color in labels:
            y = [np.median([f[key] for f in fits if f["dimensions"] == d and f["count"] == k]) for k in (1, 2, 3, 4)]
            medians[key] = y
            ax.plot([1, 2, 3, 4], y, color=color, marker="o", markersize=4, label=name)
        for k in (1, 2, 3, 4):
            ratio = medians["time_legacy"][k - 1] / medians["time_analytic"][k - 1]
            summary[f"{d}D K={k}"] = dict(
                legacy=round(medians["time_legacy"][k - 1], 3),
                analytic=round(medians["time_analytic"][k - 1], 3),
                speedup=round(ratio, 1),
            )
            ax.annotate(
                f"{ratio:.0f}×",
                (k, medians["time_analytic"][k - 1]),
                xytext=(0, -13),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        ax.set_yscale("log")
        ax.set_ylim(0.004, 60)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.7, 4.3)
        ax.set_title(f"{d}D")
        ax.set_xlabel("number of submovements")
    axes[0].set_ylabel("seconds per fit (20 restarts, log scale)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "speed.png")
    total = {key: sum(f[key] for f in fits) for key, _, _ in labels}
    summary["total"] = {k: round(v, 1) for k, v in total.items()}
    summary["windows"] = data["windows"]
    return summary


def figure_equivalence():
    data = load("equivalence.json")
    cost = data["cost_function"]["records"]
    runs = data["single_runs"]["records"]
    fits = load("speed.json")["fits"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax = axes[0]
    difference = np.array([r["relative_difference"] for r in cost])
    floor = 1e-17
    ax.hist(np.log10(np.maximum(difference, floor)), bins=np.arange(-17, -11.75, 0.25), color=BLUE, rwidth=0.9)
    ax.axvline(np.log10(np.finfo(float).eps), color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate(
        "machine precision",
        (np.log10(np.finfo(float).eps), ax.get_ylim()[1] * 0.95),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color=MUTED,
        va="top",
    )
    ax.set_xticks([-17, -16, -15, -14, -13, -12], ["0", "1e-16", "1e-15", "1e-14", "1e-13", "1e-12"])
    ax.set_xlabel("relative difference between old and new cost")
    ax.set_ylabel("random evaluations")
    ax.set_title(f"Cost function: {len(cost):,} evaluations", fontsize=9)

    def scatter(ax, old, new, title, unit):
        old, new = np.maximum(np.asarray(old), 1e-14), np.maximum(np.asarray(new), 1e-14)
        same = np.abs(old - new) <= 1e-6 + 0.01 * np.maximum(old, new)
        lower = ~same & (new < old)
        higher = ~same & (new > old)
        ax.plot([1e-14, 2], [1e-14, 2], color=MUTED, linewidth=0.8)
        for mask, color, name in (
            (same, MUTED, "same optimum"),
            (lower, BLUE, "submov lower"),
            (higher, ORANGE, "original lower"),
        ):
            ax.plot(
                old[mask],
                new[mask],
                "o",
                color=color,
                markersize=3.5,
                alpha=0.75,
                label=f"{name}: {int(mask.sum())} ({100 * mask.mean():.0f}%)",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-14, 2)
        ax.set_ylim(1e-14, 2)
        ax.set_xlabel(f"final cost, original code ({unit})")
        ax.set_ylabel("final cost, submov")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8, loc="lower right")
        return dict(
            n=int(old.size), same=int(same.sum()), submov_lower=int(lower.sum()), original_lower=int(higher.sum())
        )

    summary = dict(
        cost_evaluations=len(cost),
        cost_max_relative_difference=float(difference.max()),
        cost_max_fit_difference=float(max(r["fit_difference"] for r in cost)),
        cost_extended=int(sum(r["extended"] for r in cost)),
        cost_penalised=int(sum(r["penalty"] for r in cost)),
        single_runs=scatter(
            axes[1],
            [r["cost_legacy"] for r in runs],
            [r["cost_analytic"] for r in runs],
            f"One optimiser run from the same start: {len(runs)} runs",
            "one run",
        ),
        single_runs_fd=None,
        best_of_20=scatter(
            axes[2],
            [f["error_legacy"] for f in fits],
            [f["error_analytic"] for f in fits],
            f"Full fit, best of 20 restarts: {len(fits)} movements",
            "best of 20",
        ),
    )
    old = np.array([r["cost_legacy"] for r in runs])
    fd = np.array([r["cost_fd"] for r in runs])
    same = np.abs(old - fd) <= 1e-6 + 0.01 * np.maximum(old, fd)
    summary["single_runs_fd"] = dict(
        n=int(old.size),
        same=int(same.sum()),
        submov_lower=int((~same & (fd < old)).sum()),
        original_lower=int((~same & (fd > old)).sum()),
    )
    summary["evaluations_per_run"] = dict(
        legacy=float(np.median([r["evals_legacy"] for r in runs])),
        analytic=float(np.median([r["evals_analytic"] for r in runs])),
    )
    fig.tight_layout()
    save(fig, "equivalence.png")
    return summary


def write_tables(summary: dict) -> None:
    """Markdown tables included by docs/validation.md, so the text cannot drift from the data."""
    tables = ROOT / "docs" / "tables"
    tables.mkdir(exist_ok=True)
    if "restarts" in summary:
        lines = [
            "| | Submovements | Best optimum found: 20 restarts | 100 | 200 "
            "| Fit matches truth: 20 restarts | 100 | 200 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for cell, row in summary["restarts"].items():
            d, k = cell.split(" K=")
            lines.append(
                f"| {d} | {k} | {row['best@20']:.0f} % | {row['best@100']:.0f} % | {row['best@200']:.0f} % "
                f"| {row['truth@20']:.0f} % | {row['truth@100']:.0f} % | {row['truth@200']:.0f} % |"
            )
        (tables / "restarts.md").write_text("\n".join(lines) + "\n")
    if "speed" in summary:
        lines = ["| | Submovements | Original code | submov | Speed-up |", "|---|---|---|---|---|"]
        for cell, row in summary["speed"].items():
            if " K=" in cell:
                d, k = cell.split(" K=")
                lines.append(f"| {d} | {k} | {row['legacy']:.2f} s | {row['analytic']:.3f} s | {row['speedup']:.0f}× |")
        for row in summary["speed"]["windows"]:
            lines.append(
                f"| {row['dimensions']}D | 12 s recording, windowed | {row['time_legacy']:.1f} s "
                f"| {row['time_analytic']:.2f} s | {row['time_legacy'] / row['time_analytic']:.0f}× |"
            )
        (tables / "speed.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    summary = {}
    figure_example_fit()
    figure_single_window()
    summary["windows_example"] = figure_windows_example()
    summary["half_cycle"] = figure_half_cycle()
    for name, function, needs in (
        ("restarts", figure_restarts, "recovery_restarts.json"),
        ("direction", figure_direction, "recovery_direction.json"),
        ("noise", figure_noise, "recovery_noise.json"),
        ("windows", figure_windows_accuracy, "recovery_windows.json"),
        ("speed", figure_speed, "speed.json"),
        ("equivalence", figure_equivalence, "equivalence.json"),
    ):
        if (RESULTS / needs).exists() and (name != "equivalence" or (RESULTS / "speed.json").exists()):
            summary[name] = function()
        else:
            print("skipped", name, "(no", needs + ")")
    write_tables(summary)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", RESULTS / "summary.json")


if __name__ == "__main__":
    main()
