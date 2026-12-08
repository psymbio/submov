"""The tablet CSV loader, on files written by the test."""

from __future__ import annotations

import numpy as np
import pytest

from submov import load_tablet_csv_directory, minimum_jerk_position_1d, minimum_jerk_velocity_1d

RATE = 130.0  # Hz


def write_trial(directory, block, trial, amplitude=(120.0, 80.0), lift_first=5, samples=200, prefix="tb_subject1_"):
    """One reach of ``amplitude`` mm lasting 1 s, preceded by pen-up samples."""
    time_ms = 5000.0 + np.arange(samples) * 1000.0 / RATE
    seconds = (time_ms - time_ms[lift_first]) / 1000.0
    x = minimum_jerk_position_1d(0.2, 1.0, amplitude[0], 10.0, seconds)
    y = minimum_jerk_position_1d(0.2, 1.0, amplitude[1], 20.0, seconds)
    pressure = np.full(samples, 0.6)
    pressure[:lift_first] = 0.0
    data = np.column_stack([x, y, np.zeros(samples), pressure, time_ms])
    path = directory / f"{prefix}block{block}_trial{trial}.csv"
    np.savetxt(path, data, delimiter=",")
    return path


def test_loads_filters_and_differentiates(tmp_path):
    write_trial(tmp_path, 1, 1)
    position, velocity, time = load_tablet_csv_directory(tmp_path)
    assert len(position) == len(velocity) == len(time) == 1
    assert position[0].shape == velocity[0].shape == (195, 2)  # pen-up samples dropped
    assert time[0][0] == 0.0
    np.testing.assert_allclose(np.diff(time[0]), 1 / RATE, rtol=1e-6)  # milliseconds became seconds

    # positions are divided by 1000 and the movement survives the 5 Hz filter
    np.testing.assert_allclose(position[0][0], [0.010, 0.020], atol=1e-4)
    np.testing.assert_allclose(position[0][-1], [0.130, 0.100], atol=1e-4)
    expected = minimum_jerk_velocity_1d(0.2, 1.0, 0.120, time[0])
    np.testing.assert_allclose(velocity[0][:, 0], expected, atol=0.02 * expected.max())
    np.testing.assert_array_equal(velocity[0][0], [0.0, 0.0])


def test_trials_are_ordered_by_block_then_trial(tmp_path):
    for block, trial, amplitude in [(2, 1, 30.0), (1, 10, 20.0), (1, 2, 10.0)]:
        write_trial(tmp_path, block, trial, amplitude=(amplitude, amplitude))
    position, _, _ = load_tablet_csv_directory(tmp_path)
    travelled = [p[-1, 0] - p[0, 0] for p in position]
    np.testing.assert_allclose(travelled, [0.010, 0.020, 0.030], atol=1e-4)  # (1,2), (1,10), (2,1)


def test_other_csv_files_are_ignored(tmp_path):
    write_trial(tmp_path, 1, 1)
    (tmp_path / "notes.csv").write_text("1,2,3\n")
    assert len(load_tablet_csv_directory(tmp_path)[0]) == 1


def test_short_trial_is_skipped_with_a_warning(tmp_path):
    write_trial(tmp_path, 1, 1)
    write_trial(tmp_path, 1, 2, lift_first=195)  # only 5 pen-down samples
    with pytest.warns(UserWarning, match="Skipping tb_subject1_block1_trial2.csv: 5 pen-down samples"):
        position, velocity, time = load_tablet_csv_directory(tmp_path)
    assert len(position) == 1


def test_filter_settings_are_used(tmp_path):
    path = write_trial(tmp_path, 1, 1)
    data = np.loadtxt(path, delimiter=",")
    data[:, 0] += np.random.default_rng(0).normal(0, 1.0, data.shape[0])  # 1 mm of jitter
    np.savetxt(path, data, delimiter=",")
    _, smooth, _ = load_tablet_csv_directory(tmp_path, cutoff_hz=3.0)
    _, rough, _ = load_tablet_csv_directory(tmp_path, cutoff_hz=30.0, filter_order=4)
    assert np.std(np.diff(smooth[0][:, 0])) < np.std(np.diff(rough[0][:, 0])) / 3


def test_accepts_a_string_path(tmp_path):
    write_trial(tmp_path, 3, 4)
    assert len(load_tablet_csv_directory(str(tmp_path))[0]) == 1


def test_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="No csv files found"):
        load_tablet_csv_directory(tmp_path)


def test_no_matching_file_names(tmp_path):
    (tmp_path / "trial.csv").write_text("1,2,3,4,5\n")
    (tmp_path / "tb_block_trial.csv").write_text("1,2,3,4,5\n")  # no block/trial numbers
    with pytest.raises(ValueError, match="No files matched expected pattern"):
        load_tablet_csv_directory(tmp_path)
