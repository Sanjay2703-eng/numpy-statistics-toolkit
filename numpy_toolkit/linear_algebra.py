
import numpy as np


def matrix_dot(A, B):
    """Calculate matrix multiplication of two compatible matrices."""

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Both inputs must be 2D matrices")

    if A.shape[1] != B.shape[0]:
        raise ValueError("Incompatible matrix dimensions")

    rows = A.shape[0]
    cols = B.shape[1]
    common = A.shape[1]

    result = np.zeros((rows, cols))

    for i in range(rows):
        for j in range(cols):
            for k in range(common):
                result[i, j] += A[i, k] * B[k, j]

    return result


def matrix_transpose(A):
    """Return the transpose of a matrix."""

    A = np.asarray(A, dtype=float)

    if A.ndim != 2:
        raise ValueError("Input must be a 2D matrix")

    rows, cols = A.shape
    result = np.zeros((cols, rows))

    for i in range(rows):
        for j in range(cols):
            result[j, i] = A[i, j]

    return result


def matrix_determinant(A):
    """Calculate a square matrix determinant using elimination."""

    A = np.array(A, dtype=float, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")

    n = A.shape[0]
    determinant = 1.0

    for i in range(n):
        pivot = i + np.argmax(np.abs(A[i:, i]))

        if np.isclose(A[pivot, i], 0):
            return 0.0

        if pivot != i:
            A[[i, pivot]] = A[[pivot, i]]
            determinant *= -1

        pivot_value = A[i, i]
        determinant *= pivot_value

        for j in range(i + 1, n):
            factor = A[j, i] / pivot_value
            A[j, i:] -= factor * A[i, i:]

    return determinant


def gaussian_elimination(A, b):
    """Solve Ax = b using Gaussian elimination and back substitution."""

    A = np.array(A, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")

    n = A.shape[0]

    if b.ndim != 1 or b.size != n:
        raise ValueError("b must be a vector matching A")

    augmented = np.column_stack((A, b))

    # Forward elimination
    for i in range(n):
        pivot = i + np.argmax(np.abs(augmented[i:, i]))

        if np.isclose(augmented[pivot, i], 0):
            raise ValueError("System has no unique solution")

        if pivot != i:
            augmented[[i, pivot]] = augmented[[pivot, i]]

        for j in range(i + 1, n):
            factor = augmented[j, i] / augmented[i, i]
            augmented[j, i:] -= factor * augmented[i, i:]

    # Back substitution
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            augmented[i, -1]
            - np.dot(augmented[i, i + 1:n], x[i + 1:n])
        ) / augmented[i, i]

    return x


if __name__ == "__main__":

    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])

    print("Dot product:")
    print(matrix_dot(A, B))

    print("\nTranspose:")
    print(matrix_transpose(A))

    print("\nDeterminant:")
    print(matrix_determinant(A))

    coefficients = np.array([[2, 1], [1, 3]])
    constants = np.array([5, 6])

    print("\nGaussian elimination:")
    print(gaussian_elimination(coefficients, constants))
