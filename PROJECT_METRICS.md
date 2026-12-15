# Project Success Metrics

## 1. Numerical Accuracy
- Our calculations must match NumPy's expected results.
- Tolerance: 1e-8.
- Validation using `numpy.allclose()`.

## 2. Performance
- Compare NumPy operations against equivalent Python loops.
- Measure execution time.
- Calculate speedup for different input sizes.

## 3. Test Coverage
- Test normal inputs.
- Test empty arrays and edge cases where applicable.
- All automated tests should pass.

## 4. Dataset
- Random numerical arrays.
- Iris dataset: 150 rows and 4 numerical features.

## Completion Criteria
The project is successful when calculations are accurate, tests pass, and benchmark results are documented.