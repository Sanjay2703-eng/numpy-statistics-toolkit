
import numpy as np

from statistics import (
    mean,
    median,
    variance,
    standard_deviation,
    covariance,
    correlation,
    z_score,
    min_max_scaling
)

# Test data
data = np.array([1, 2, 3, 4, 5], dtype=float)

x = np.array([1, 2, 3], dtype=float)
y = np.array([2, 4, 6], dtype=float)

# Compare our functions with NumPy
tests = {
    "Mean": (mean(data), np.mean(data)),
    "Median": (median(data), np.median(data)),
    "Variance": (variance(data), np.var(data)),
    "Standard deviation": (
        standard_deviation(data), np.std(data)
    ),
    "Covariance": (
        covariance(x, y), np.cov(x, y, ddof=0)[0, 1]
    ),
    "Correlation": (
        correlation(x, y), np.corrcoef(x, y)[0, 1]
    ),
    "Z-score": (
        z_score(data),
        (data - np.mean(data)) / np.std(data)
    ),
    "Min-max scaling": (
        min_max_scaling(data),
        (data - np.min(data)) / (np.max(data) - np.min(data))
    )
}

# Validate
for name, (our_result, numpy_result) in tests.items():
    passed = np.allclose(
        our_result,
        numpy_result,
        atol=1e-8
    )

    print(f"{name}: {'PASS' if passed else 'FAIL'}")
