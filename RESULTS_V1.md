# Results V1 --- NumPy Statistics Toolkit

## 1. Dataset Information

-   Dataset: Iris
-   Total rows: 150
-   Total columns: 5
-   Numerical features: 4
-   Missing values: 0

## 2. Statistics Results

  Operation            Custom Implementation   Baseline / NumPy   Status
  -------------------- ----------------------- ------------------ --------
  Mean                 Matches                 Matches            PASS
  Median               Matches                 Matches            PASS
  Variance             Matches                 Matches            PASS
  Standard Deviation   Matches                 Matches            PASS
  Covariance           Matches                 Matches            PASS
  Correlation          Matches                 Matches            PASS
  Z-score              Matches                 Matches            PASS
  Min-Max Scaling      Matches                 Matches            PASS

Validation: 8/8 operations passed.

## 3. Linear Algebra Results

  Operation              Result                       Status
  ---------------------- ---------------------------- ----------
  Matrix Dot Product     \[\[19, 22\], \[43, 50\]\]   Executed
  Matrix Transpose       \[\[1, 3\], \[2, 4\]\]       Executed
  Determinant            -2.0                         Executed
  Gaussian Elimination   \[1.8, 1.4\]                 Executed

Note: The four operations executed successfully. Independent comparisons
against NumPy are still to be added.

## 4. Iris Dataset Statistics

### Mean

\[5.84333333, 3.054, 3.75866667, 1.19866667\]

### Median

\[5.8, 3.0, 4.35, 1.3\]

### Variance

\[0.68112222, 0.18675067, 3.09242489, 0.57853156\]

### Standard Deviation

\[0.82530129, 0.43214658, 1.75852918, 0.76061262\]

### Correlation

-0.10936924995064938

## 5. Execution Summary

  Script              Result
  ------------------- ----------
  baseline.py         SUCCESS
  validate.py         8/8 PASS
  linear_algebra.py   SUCCESS
  iris_analysis.py    SUCCESS

## 6. Conclusion

The first end-to-end execution of the NumPy Statistics Toolkit was
successful.

All eight statistical operations passed validation against NumPy on the
validation tests.

The Iris analysis now uses all 150 records. The earlier 149-row issue
was fixed by reading the CSV without treating its first row as a header.

Performance benchmarking is still pending. Independent numerical
comparisons for the linear algebra operations are also pending.
