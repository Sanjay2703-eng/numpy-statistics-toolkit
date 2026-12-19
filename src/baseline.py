
# =====================================
# PROJECT 1: NUMPY STATISTICS TOOLKIT
# DAY 2: DATA LOADING AND BASELINE
# =====================================

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

# 1. Load the Iris dataset
project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "raw" / "iris.csv"

df = pd.read_csv(data_path, header=None)

# 2. Inspect the dataset
print("\n--- DATA INSPECTION ---")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# 3. Separate features and labels
X = df.iloc[:, :4].to_numpy(dtype=float)
y = df.iloc[:, 4].to_numpy()

feature_names = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

print("\nFeature array shape:", X.shape)
print("Labels shape:", y.shape)

# 4. NumPy baseline
numpy_results = {
    "mean": np.mean(X, axis=0),
    "median": np.median(X, axis=0),
    "variance": np.var(X, axis=0, ddof=0),
    "std_dev": np.std(X, axis=0, ddof=0)
}

# 5. SciPy baseline
scipy_results = {
    "mean": stats.tmean(X, axis=0),
    "median": stats.scoreatpercentile(
        X, 50, axis=0, interpolation_method="fraction"
    ),
    "variance": stats.tvar(X, axis=0, ddof=0),
    "std_dev": stats.tstd(X, axis=0, ddof=0)
}

# 6. Display and compare results
print("\n--- BASELINE RESULTS ---")

for metric in numpy_results:
    print(f"\n{metric.upper()}")

    print("NumPy:", numpy_results[metric])
    print("SciPy:", scipy_results[metric])

    match = np.allclose(
        numpy_results[metric],
        scipy_results[metric],
        atol=1e-8
    )

    print("Results match:", match)

# 7. Record baseline results
baseline_df = pd.DataFrame(
    numpy_results,
    index=feature_names
)

output_path = project_root / "data" / "processed" / "baseline_results.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

baseline_df.to_csv(output_path)

print("\nBaseline results saved to:", output_path)
