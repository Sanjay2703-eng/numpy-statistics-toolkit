# NumPy Statistics Toolkit

A tested NumPy-based statistics and linear algebra toolkit that delivers accurate numerical results and demonstrates performance improvements over traditional Python loops.

## Features

### Statistics

The `numpy_toolkit.statistics` module provides:

- `mean(data)` — arithmetic mean.
- `median(data)` — median.
- `variance(data)` — population variance (`ddof=0`).
- `standard_deviation(data)` — population standard deviation.
- `covariance(x, y)` — population covariance for two one-dimensional inputs.
- `correlation(x, y)` — Pearson correlation for two one-dimensional inputs.
- `z_score(data)` — standardises values using the population mean and standard deviation.
- `min_max_scaling(data)` — scales values to the range `[0, 1]`.

The mean, median, variance, standard deviation, z-score, and min-max scaling functions support one-dimensional and two-dimensional numerical data. For two-dimensional input, calculations are performed column-wise.

### Linear algebra

The `numpy_toolkit.linear_algebra` module provides:

- `matrix_dot(A, B)` — matrix multiplication.
- `matrix_transpose(A)` — matrix transpose.
- `matrix_determinant(A)` — determinant using elimination with pivoting.
- `gaussian_elimination(A, b)` — solves a linear system using Gaussian elimination and back substitution.

## Requirements

- Python 3.10 or newer
- NumPy

For development and tests, pytest is also required.

## Installation

Clone or download this repository, then open a terminal in the project root.

Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the package and development dependency:

```powershell
python -m pip install -e ".[dev]"
```

## Quick start

```python
from numpy_toolkit import mean, median, variance, matrix_dot

values = [1, 2, 3, 4, 5]

print("Mean:", mean(values))
print("Median:", median(values))
print("Population variance:", variance(values))

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]

print("Matrix product:")
print(matrix_dot(A, B))
```

Expected matrix product:

```text
[[19. 22.]
 [43. 50.]]
```

You can also import the functions directly from their modules:

```python
from numpy_toolkit.statistics import z_score, correlation
from numpy_toolkit.linear_algebra import matrix_determinant, gaussian_elimination
```

## Run the tests

From the project root, with the virtual environment activated:

```powershell
python -m pytest -v
```

The current test suite contains 15 tests covering the statistics and linear algebra functions, including selected invalid and edge-case inputs.

## Project structure

```text
numpy-statistics-toolkit/
├── data/
│   ├── raw/
│   │   └── iris.csv
│   └── processed/
│       └── baseline_results.csv
├── numpy_toolkit/
│   ├── __init__.py
│   ├── statistics.py
│   └── linear_algebra.py
├── src/
│   ├── baseline.py
│   ├── iris_analysis.py
│   ├── statistics.py
│   ├── linear_algebra.py
│   └── validate.py
├── tests/
│   ├── __init__.py
│   ├── test_statistics.py
│   └── test_linear_algebra.py
├── .gitignore
├── pyproject.toml
├── PROJECT_METRICS.md
├── RESULTS_V1.md
└── README.md
```

## Validation and project goals

The project uses NumPy as a reference for numerical validation. The target numerical tolerance is `1e-8`. The Iris dataset is used as a real-world CSV example, alongside generated numerical data.

The current automated test suite passes all 15 tests. Performance benchmarking against traditional Python loops is a separate project validation task; consult `RESULTS_V1.md` for the recorded results and remaining validation notes.

## Notes

- Variance and standard deviation use the population definition (`ddof=0`).
- Correlation is undefined for constant data and raises `ValueError`.
- Z-score standardisation and min-max scaling also raise `ValueError` when the input contains a constant feature.
- This project is intended as an educational and practical implementation of numerical operations using NumPy.
