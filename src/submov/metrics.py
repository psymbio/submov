"""Summary metrics of a decomposition."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["calculate_overlap", "calculate_relative_onset"]

FloatArray = NDArray[np.float64]


def calculate_overlap(t0: ArrayLike, duration: ArrayLike) -> tuple[FloatArray, float]:
    """Temporal overlap between every pair of submovements.

    The overlap of a pair is the time both are active divided by the duration
    of the shorter one: 0 means they do not overlap, 1 means the shorter one
    lies entirely inside the longer one.

    Parameters
    ----------
    t0 : array_like, shape (n,)
        Onset times.
    duration : array_like, shape (n,)
        Durations.

    Returns
    -------
    overlap_matrix : ndarray, shape (n, n)
        Symmetric matrix of pairwise overlaps with a zero diagonal.
    mean_overlap : float
        Mean over all distinct pairs; 0 when there are fewer than two
        submovements.

    Examples
    --------
    >>> matrix, mean = calculate_overlap([0.0, 0.3], [0.5, 0.4])
    >>> round(float(matrix[0, 1]), 3), round(mean, 3)
    (0.5, 0.5)
    """
    t0 = np.asarray(t0, dtype=float)
    duration = np.asarray(duration, dtype=float)
    n = t0.size
    if n < 2:
        return np.zeros((n, n)), 0.0

    starts = t0[:, None]
    ends = (t0 + duration)[:, None]
    overlap = np.maximum(0.0, np.minimum(ends, ends.T) - np.maximum(starts, starts.T))

    min_duration = np.minimum(duration[:, None], duration[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        overlap_norm = np.where(min_duration > 0, overlap / min_duration, 0.0)
    np.fill_diagonal(overlap_norm, 0.0)

    mean_overlap = float(np.mean(overlap_norm[np.triu_indices(n, k=1)]))
    return overlap_norm, mean_overlap


def calculate_relative_onset(t0: ArrayLike) -> FloatArray:
    """Time between each onset and the previous one.

    Parameters
    ----------
    t0 : array_like, shape (n,)
        Onset times, in the order of interest (usually sorted).

    Returns
    -------
    ndarray, shape (n,)
        ``[0, t0[1] - t0[0], t0[2] - t0[1], ...]``.

    Examples
    --------
    >>> calculate_relative_onset([0.1, 0.4, 1.0])
    array([0. , 0.3, 0.6])
    """
    t0 = np.asarray(t0, dtype=float)
    relative = np.zeros_like(t0)
    relative[1:] = np.diff(t0)
    return relative
