from __future__ import annotations

import numpy as np
import pytest

from submov import calculate_overlap, calculate_relative_onset


class TestOverlap:
    def test_disjoint_submovements_do_not_overlap(self):
        matrix, mean = calculate_overlap([0.0, 1.0], [0.5, 0.5])
        np.testing.assert_array_equal(matrix, np.zeros((2, 2)))
        assert mean == 0.0

    def test_touching_submovements_do_not_overlap(self):
        assert calculate_overlap([0.0, 0.5], [0.5, 0.5])[1] == 0.0

    def test_nested_submovement_overlaps_completely(self):
        matrix, mean = calculate_overlap([0.0, 0.2], [1.0, 0.3])
        assert matrix[0, 1] == matrix[1, 0] == pytest.approx(1.0)
        assert mean == pytest.approx(1.0)

    def test_partial_overlap_is_normalised_by_the_shorter_duration(self):
        matrix, mean = calculate_overlap([0.0, 0.3], [0.5, 0.4])  # 0.2 s shared, shorter lasts 0.4 s
        assert matrix[0, 1] == pytest.approx(0.5)
        assert mean == pytest.approx(0.5)

    def test_three_submovements(self):
        matrix, mean = calculate_overlap([0.1, 0.2, 0.5], [0.4, 0.3, 0.2])
        expected = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(matrix, expected, atol=1e-12)
        assert mean == pytest.approx(1 / 3)
        np.testing.assert_array_equal(matrix, matrix.T)
        assert np.all(np.diag(matrix) == 0)

    def test_values_are_between_zero_and_one(self, rng):
        matrix, mean = calculate_overlap(rng.uniform(0, 3, 30), rng.uniform(0.1, 1, 30))
        assert matrix.min() >= 0 and matrix.max() <= 1 + 1e-12
        assert 0 <= mean <= 1

    def test_zero_duration_does_not_divide_by_zero(self):
        matrix, mean = calculate_overlap([0.0, 0.2], [0.5, 0.0])
        assert np.all(np.isfinite(matrix)) and mean == 0.0

    @pytest.mark.parametrize("n", [0, 1])
    def test_fewer_than_two_submovements(self, n):
        matrix, mean = calculate_overlap(np.zeros(n), np.ones(n))
        assert matrix.shape == (n, n) and mean == 0.0


class TestRelativeOnset:
    def test_values(self):
        np.testing.assert_allclose(calculate_relative_onset([0.1, 0.4, 1.0]), [0.0, 0.3, 0.6])

    def test_first_entry_is_zero_and_shape_is_kept(self, rng):
        onsets = np.sort(rng.uniform(0, 5, 12))
        relative = calculate_relative_onset(onsets)
        assert relative.shape == onsets.shape and relative[0] == 0.0
        np.testing.assert_allclose(np.cumsum(relative) + onsets[0], onsets)

    def test_empty_and_single(self):
        assert calculate_relative_onset([]).shape == (0,)
        np.testing.assert_array_equal(calculate_relative_onset([0.7]), [0.0])
