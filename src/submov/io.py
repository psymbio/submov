"""Loaders for experimental data sets."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt

__all__ = ["load_tablet_csv_directory"]

FloatArray = NDArray[np.float64]

_TRIAL_PATTERN = re.compile(r"tb_.*block(\d+)_trial(\d+)\.csv")


def load_tablet_csv_directory(
    dir_name: str | Path,
    cutoff_hz: float = 5.0,
    filter_order: int = 2,
) -> tuple[list[FloatArray], list[FloatArray], list[FloatArray]]:
    """Load pen-tablet trials from a directory of CSV files.

    Each file holds one trial and is named ``tb_*block<block>_trial<trial>.csv``.
    Columns (0-based) are: 0 and 1, x and y position; 3, pen pressure; 4, time
    stamp in milliseconds.  Only samples with pressure greater than zero are
    kept.  Positions are divided by 1000 (so tablet units of a millimetre
    become metres), low-pass filtered (zero-phase Butterworth) and
    differentiated.

    Parameters
    ----------
    dir_name : str or Path
        Directory containing the CSV files.
    cutoff_hz : float, default 5.0
        Cut-off frequency of the low-pass filter.
    filter_order : int, default 2
        Order of the Butterworth filter (applied forwards and backwards).

    Returns
    -------
    position_filtered : list of ndarray, shape (n_samples, 2)
        Filtered position of each trial (file units divided by 1000).
    velocity : list of ndarray, shape (n_samples, 2)
        Velocity of each trial; the first sample is zero.
    time : list of ndarray, shape (n_samples,)
        Time of each trial in seconds, starting at 0.

    Trials are ordered by block, then by trial number.

    Raises
    ------
    ValueError
        If the directory holds no CSV file, or none with the expected name.

    Warns
    -----
    UserWarning
        If a trial is skipped because it has too few pen-down samples to
        filter.

    Notes
    -----
    The velocity is computed with the trial's median sampling interval, so
    the time stamps are assumed to be (close to) evenly spaced.
    """
    directory = Path(dir_name)
    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        raise ValueError(f"No csv files found in {directory}")

    trial_records = []
    for file_path in csv_files:
        match = _TRIAL_PATTERN.search(file_path.name)
        if match is not None:
            trial_records.append((int(match.group(1)), int(match.group(2)), file_path))
    if not trial_records:
        raise ValueError("No files matched expected pattern tb_*block*_trial*.csv")
    trial_records.sort(key=lambda item: (item[0], item[1]))

    # filtfilt pads each end with 3 * (order + 1) samples and needs more data than that.
    min_samples = 3 * (filter_order + 1) + 1

    position_filtered, velocity, time = [], [], []
    for _, _, file_path in trial_records:
        data = np.loadtxt(file_path, delimiter=",", ndmin=2)
        pen_down = data[:, 3] > 0
        position = data[pen_down, :2] / 1000
        trial_time = data[pen_down, 4] / 1000

        if position.shape[0] < min_samples:
            warnings.warn(
                f"Skipping {file_path.name}: {position.shape[0]} pen-down samples, need at least {min_samples}",
                stacklevel=2,
            )
            continue

        trial_time = trial_time - trial_time[0]
        dt = np.median(np.diff(trial_time))
        b, a = butter(filter_order, cutoff_hz / ((1 / dt) / 2))
        filtered = filtfilt(b, a, position, axis=0)

        time.append(trial_time)
        position_filtered.append(filtered)
        velocity.append(np.vstack([[0, 0], np.diff(filtered, axis=0) / dt]))

    return position_filtered, velocity, time
