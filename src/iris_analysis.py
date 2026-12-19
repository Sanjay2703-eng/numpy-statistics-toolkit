
import pandas as pd
import numpy as np

from statistics import (
    mean,
    median,
    variance,
    standard_deviation,
    correlation,
    z_score,
    min_max_scaling
)

# Load Iris dataset
df = pd.read_csv("data/raw/iris.csv", header=None)
print("Dataset shape:", df.shape)

# Select numerical columns
X = df.iloc[:, :4].to_numpy(dtype=float)

# Calculate statistics
print("Means:")
print(mean(X))

print("\nMedians:")
print(median(X))

print("\nVariances:")
print(variance(X))

print("\nStandard deviations:")
print(standard_deviation(X))

# Correlation between first two features
print("\nCorrelation:")
print(correlation(X[:, 0], X[:, 1]))

# Scale the first feature
print("\nMin-max scaled first feature:")
print(min_max_scaling(X[:, 0])[:5])

# Z-score first feature
print("\nZ-scores of first feature:")
print(z_score(X[:, 0])[:5])
