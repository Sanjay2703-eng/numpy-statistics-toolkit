
import numpy as np


def mean(data):
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Data cannot be empty")

    return np.sum(data, axis=0) / data.shape[0]


def median(data):
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Data cannot be empty")

    data = np.sort(data, axis=0)
    n = data.shape[0]
    middle = n // 2

    if n % 2 == 1:
        return data[middle]

    return (data[middle - 1] + data[middle]) / 2


def variance(data):
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Data cannot be empty")

    average = mean(data)
    squared_differences = (data - average) ** 2

    return np.sum(squared_differences, axis=0) / data.shape[0]


def standard_deviation(data):
    return np.sqrt(variance(data))


def covariance(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if x.size == 0 or x.size != y.size:
        raise ValueError("Inputs must have equal, non-zero lengths")

    x_centered = x - mean(x)
    y_centered = y - mean(y)

    return np.sum(x_centered * y_centered) / x.size


def correlation(x, y):
    denominator = standard_deviation(x) * standard_deviation(y)

    if denominator == 0:
        raise ValueError("Correlation is undefined for constant data")

    return covariance(x, y) / denominator


def z_score(data):
    data = np.asarray(data, dtype=float)
    std = standard_deviation(data)

    if np.any(std == 0):
        raise ValueError("Z-score is undefined for constant data")

    return (data - mean(data)) / std


def min_max_scaling(data):
    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError("Data cannot be empty")

    minimum = np.min(data, axis=0)
    maximum = np.max(data, axis=0)

    if np.any(maximum == minimum):
        raise ValueError("Cannot scale constant data")

    return (data - minimum) / (maximum - minimum)


if __name__ == "__main__":
    data = [1, 2, 3, 4, 5]

    print("Mean:", mean(data))
    print("Median:", median(data))
    print("Variance:", variance(data))
    print("Standard deviation:", standard_deviation(data))
    print("Z-scores:", z_score(data))
    print("Min-max scaling:", min_max_scaling(data))

    x = [1, 2, 3]
    y = [2, 4, 6]

    print("Covariance:", covariance(x, y))
    print("Correlation:", correlation(x, y))
