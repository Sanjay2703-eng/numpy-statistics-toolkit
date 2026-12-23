import numpy as np
import pytest

from numpy_toolkit.statistics import (
    mean,
    median,
    variance,
    standard_deviation,
    covariance,
    correlation,
    z_score,
    min_max_scaling,
)


def test_mean():
    assert np.allclose(mean([1, 2, 3, 4]), 2.5)


def test_median():
    assert np.allclose(median([1, 2, 3, 4]), 2.5)


def test_variance():
    assert np.allclose(variance([1, 2, 3, 4]), np.var([1, 2, 3, 4]))


def test_standard_deviation():
    assert np.allclose(
        standard_deviation([1, 2, 3, 4]),
        np.std([1, 2, 3, 4])
    )


def test_covariance():
    assert np.allclose(
        covariance([1, 2, 3], [2, 4, 6]),
        np.cov([1, 2, 3], [2, 4, 6], ddof=0)[0, 1]
    )


def test_correlation():
    assert np.allclose(correlation([1, 2, 3], [2, 4, 6]), 1.0)


def test_z_score():
    assert np.allclose(
        z_score([1, 2, 3]),
        (np.array([1, 2, 3]) - 2) / np.std([1, 2, 3])
    )


def test_min_max_scaling():
    assert np.allclose(min_max_scaling([1, 2, 3]), [0, 0.5, 1])


def test_mean_empty_data():
    with pytest.raises(ValueError):
        mean([])


def test_correlation_constant_data():
    with pytest.raises(ValueError):
        correlation([2, 2, 2], [1, 2, 3])


def test_min_max_constant_data():
    with pytest.raises(ValueError):
        min_max_scaling([5, 5, 5])