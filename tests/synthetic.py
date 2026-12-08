"""Synthetic movements with known submovements, shared by tests and benchmarks."""

from __future__ import annotations

import os

import numpy as np

from submov import reconstruct_velocity

#: Set SUBMOV_TEST_SEED_OFFSET=1, 2, ... to run the whole suite with different random starting
#: points.  A test that only passes for one particular set of starts also fails on another
#: platform or library version, where rounding differs; this is how such tests are found.
SEED_OFFSET = int(os.environ.get("SUBMOV_TEST_SEED_OFFSET", "0"))

MIN_SPACING = 0.2  # a little more than the default minOnsetSpacing of 0.167 s


def random_parameters(
    rng: np.random.Generator,
    dimensions: int,
    count: int,
    window: float = 3.0,
    duration_range: tuple[float, float] = (0.3, 0.9),
    amplitude_range: tuple[float, float] = (0.3, 2.0),
    positive_y: bool = True,
) -> np.ndarray:
    """Draw ``count`` submovements that satisfy the default fitting constraints.

    Onsets are at least ``MIN_SPACING`` apart, every submovement ends inside
    ``[0, window]`` and each amplitude component has a magnitude inside
    ``amplitude_range`` with a random sign (the y component is positive when
    ``positive_y`` is set, matching the default ``y_rng``).

    Returns an array of shape ``(count, dimensions + 2)`` sorted by onset.
    """
    while True:
        duration = rng.uniform(*duration_range, count)
        onset = np.sort(rng.uniform(0.0, window - duration_range[1], count))
        order = np.argsort(onset)
        onset, duration = onset[order], duration[order]
        if count == 1 or np.min(np.diff(onset)) >= MIN_SPACING:
            break
    magnitude = rng.uniform(*amplitude_range, (count, dimensions))
    sign = rng.choice([-1.0, 1.0], (count, dimensions))
    if positive_y and dimensions > 1:
        sign[:, 1] = 1.0
    return np.column_stack([onset, duration, magnitude * sign])


def random_movement(
    rng: np.random.Generator,
    dimensions: int,
    count: int,
    window: float = 3.0,
    dt: float = 0.005,
    noise: float = 0.0,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A random movement: ``(time, velocity, true_parameters)``.

    ``noise`` is the standard deviation of white Gaussian noise added to the
    velocity, as a fraction of the peak speed of the clean movement.
    """
    parameters = random_parameters(rng, dimensions, count, window, **kwargs)
    time = np.arange(0.0, window + dt / 2, dt)
    velocity = reconstruct_velocity(parameters, time, dimensions)
    if noise > 0:
        speed = np.abs(velocity) if dimensions == 1 else np.linalg.norm(velocity, axis=1)
        velocity = velocity + rng.normal(0.0, noise * speed.max(), velocity.shape)
    return time, velocity, parameters


def random_sequence(
    rng: np.random.Generator,
    dimensions: int,
    length: float = 12.0,
    dt: float = 0.01,
    interval_range: tuple[float, float] = (0.4, 1.3),
    duration_range: tuple[float, float] = (0.3, 0.8),
    amplitude_range: tuple[float, float] = (0.3, 1.5),
    positive_y: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A long recording made of a train of partly overlapping submovements."""
    rows = []
    onset = rng.uniform(0.1, 0.5)
    while True:
        duration = rng.uniform(*duration_range)
        if onset + duration > length - 0.2:
            break
        amplitude = rng.uniform(*amplitude_range, dimensions) * rng.choice([-1.0, 1.0], dimensions)
        if positive_y and dimensions > 1:
            amplitude[1] = abs(amplitude[1])
        rows.append([onset, duration, *amplitude])
        onset += rng.uniform(*interval_range)
    parameters = np.asarray(rows)
    time = np.arange(0.0, length + dt / 2, dt)
    return time, reconstruct_velocity(parameters, time, dimensions), parameters


def parameter_errors(estimate: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    """Largest absolute error in onset, duration and amplitude (both sorted by onset)."""
    width = truth.shape[1]
    estimate = np.asarray(estimate, dtype=float).reshape(-1, width)
    estimate = estimate[np.argsort(estimate[:, 0])]
    truth = truth[np.argsort(truth[:, 0])]
    difference = np.abs(estimate - truth)
    return float(difference[:, 0].max()), float(difference[:, 1].max()), float(difference[:, 2:].max())


def is_recovered(estimate, truth, onset_tol=0.02, duration_tol=0.04, amplitude_tol=0.05) -> bool:
    """Whether every parameter of every submovement is within tolerance of the truth."""
    estimate = np.asarray(estimate, dtype=float)
    if estimate.ndim == 0 or estimate.size != truth.size or np.isnan(estimate).any():
        return False
    onset, duration, amplitude = parameter_errors(estimate, truth)
    return onset <= onset_tol and duration <= duration_tol and amplitude <= amplitude_tol


def match_submovements(estimate: np.ndarray, truth: np.ndarray, onset_tol: float = 0.1):
    """Greedy one-to-one matching of detected to true submovements by onset.

    Returns ``(pairs, recall, precision)`` where ``pairs`` is a list of
    ``(estimate_index, truth_index)``.
    """
    pairs = []
    if len(estimate) and len(truth):
        distance = np.abs(estimate[:, None, 0] - truth[None, :, 0])
        used_e, used_t = set(), set()
        for flat in np.argsort(distance, axis=None):
            i, j = np.unravel_index(flat, distance.shape)
            if distance[i, j] > onset_tol:
                break
            if i in used_e or j in used_t:
                continue
            used_e.add(i)
            used_t.add(j)
            pairs.append((int(i), int(j)))
    recall = len(pairs) / len(truth) if len(truth) else 1.0
    precision = len(pairs) / len(estimate) if len(estimate) else 1.0
    return pairs, recall, precision
