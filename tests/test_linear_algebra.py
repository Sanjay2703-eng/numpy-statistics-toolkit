import numpy as np

from numpy_toolkit.linear_algebra import (
    matrix_dot,
    matrix_transpose,
    matrix_determinant,
    gaussian_elimination,
)


def test_matrix_dot():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]

    expected = [[19, 22], [43, 50]]

    assert np.allclose(matrix_dot(A, B), expected)


def test_matrix_transpose():
    A = [[1, 2], [3, 4]]

    expected = [[1, 3], [2, 4]]

    assert np.allclose(matrix_transpose(A), expected)


def test_matrix_determinant():
    A = [[1, 2], [3, 4]]

    assert np.isclose(matrix_determinant(A), -2.0)


def test_gaussian_elimination():
    A = [[2, 1], [1, 1]]
    b = [5, 3]

    expected = [2, 1]

    assert np.allclose(gaussian_elimination(A, b), expected)