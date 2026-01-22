# BMisc (Python)

A Python port of the [BMisc R package](https://github.com/bcallaway11/BMisc) by Brantly Callaway.

[![PyPI version](https://badge.fury.io/py/bmisc.svg)](https://badge.fury.io/py/bmisc)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)

## Overview

BMisc provides miscellaneous functions for working with:
- **Panel data**: Balancing panels, converting formats, block bootstrap
- **Distribution functions**: Creating, combining, and inverting ECDFs
- **Weighted statistics**: Weighted mean, quantiles, and ECDFs
- **Formula manipulation**: Parsing and modifying formula-like specifications
- **Bootstrap methods**: Fast multiplier bootstrap using Numba JIT compilation

## Installation

```bash
pip install bmisc
```

Or install from source:

```bash
git clone https://github.com/bcallaway11/BMisc.git
cd BMisc/python
pip install -e .
```

## Dependencies

- numpy >= 1.20.0
- pandas >= 1.3.0
- scipy >= 1.7.0
- numba >= 0.54.0

## Quick Start

### Working with Distribution Functions

```python
import numpy as np
from bmisc import make_dist, invert_ecdf

# Create a distribution function from data
y = np.sort(np.random.randn(100))
u = np.sort(np.random.rand(100))
F = make_dist(y, u)

# Evaluate the CDF
print(F(0))  # P(Y <= 0)

# Get the quantile function
Q = invert_ecdf(F)
print(Q(0.5))  # Median
```

### Working with Panel Data

```python
import pandas as pd
import numpy as np
from bmisc import make_balanced_panel, panel2cs2

# Create sample panel data
n_ids = 100
n_periods = 2
id_col = np.repeat(np.arange(1, n_ids + 1), n_periods)
t_col = np.tile([1, 2], n_ids)
y_col = np.random.randn(n_ids * n_periods)

dta = pd.DataFrame({'id': id_col, 't': t_col, 'y': y_col})

# Drop row to create unbalanced panel
dta = dta.drop(6)
print(f"Before balancing: {len(dta)} rows")

# Balance the panel
dta_balanced = make_balanced_panel(dta, idname='id', tname='t')
print(f"After balancing: {len(dta_balanced)} rows")

# Convert to cross-sectional format
cs_data = panel2cs2(dta_balanced, yname='y', idname='id', tname='t')
print(cs_data[['.y0', '.y1', '.dy']].head())
```

### Multiplier Bootstrap

```python
import numpy as np
from bmisc import multiplier_bootstrap

# Sample influence function (n x k matrix)
n = 1000
k = 5
inf_func = np.random.randn(n, k)

# Run multiplier bootstrap (fast, uses Numba)
boot_results = multiplier_bootstrap(inf_func, biters=1000)
print(f"Bootstrap results shape: {boot_results.shape}")

# Compute standard errors
se = np.std(boot_results, axis=0)
print(f"Standard errors: {se}")
```

### Weighted Statistics

```python
import numpy as np
from bmisc import weighted_mean, weighted_quantile, weighted_ecdf

y = np.random.randn(100)
weights = np.random.rand(100)

# Weighted mean
wm = weighted_mean(y, weights)
print(f"Weighted mean: {wm:.4f}")

# Weighted quantiles
wq = weighted_quantile([0.25, 0.5, 0.75], y, weights)
print(f"Weighted quartiles: {wq}")

# Weighted ECDF
F = weighted_ecdf(y, weights=weights)
print(f"F(0): {F(0):.4f}")
```

### Formula Manipulation

```python
from bmisc import rhs_vars, lhs_vars, toformula, add_cov_to_formula

# Parse formula
formula = "y ~ x1 + x2 + x3"
print(f"LHS: {lhs_vars(formula)}")
print(f"RHS: {rhs_vars(formula)}")

# Build formula
new_formula = toformula("outcome", ["treat", "age", "gender"])
print(f"New formula: {new_formula}")

# Add covariates
updated = add_cov_to_formula(["region", "year"], formula)
print(f"Updated: {updated}")
```

## API Reference

### Panel Data Functions

| Function | Description |
|----------|-------------|
| `make_balanced_panel()` | Drop observations to create balanced panel |
| `panel2cs()` | Convert 2-period panel to cross-section |
| `panel2cs2()` | Improved panel to cross-section conversion |
| `block_boot_sample()` | Block bootstrap for panel data |
| `cs2panel()` | Cross-section to panel (rank invariance) |
| `subsample()` | Random subsample of panel data |
| `get_group()` | Calculate treatment group in staggered adoption |
| `get_YiGmin1()` | Outcome in period before treatment |
| `get_lagYi()` | Lagged outcomes |
| `get_first_difference()` | First differences |

### Distribution Functions

| Function | Description |
|----------|-------------|
| `make_dist()` | Create ECDF from values and CDF |
| `invert_ecdf()` | Invert ECDF to get quantile function |
| `combine_ecdfs()` | Weighted combination of ECDFs |
| `weighted_quantile()` | Weighted quantiles |
| `weighted_mean()` | Weighted mean |
| `weighted_ecdf()` | Weighted ECDF |

### Bootstrap Functions

| Function | Description |
|----------|-------------|
| `multiplier_bootstrap()` | Fast multiplier bootstrap (Numba JIT) |
| `element_wise_mult()` | Element-wise mult for bootstrap |

### Formula Functions

| Function | Description |
|----------|-------------|
| `rhs_vars()` | Extract RHS variables from formula |
| `lhs_vars()` | Extract LHS variable from formula |
| `toformula()` | Create formula from variable names |
| `add_cov_to_formula()` | Add covariates to formula |
| `drop_cov_from_formula()` | Remove covariates from formula |

## Differences from R Version

This Python port aims to replicate all functionality from the R BMisc package:

1. **Performance**: Uses Numba JIT compilation for the multiplier bootstrap, achieving similar performance to the Rcpp implementation.

2. **API**: Function names and parameters match the R version. Legacy function names (e.g., `makeBalancedPanel`) are provided as aliases.

3. **Data structures**: Uses pandas DataFrames instead of R data.frames, and numpy arrays instead of R vectors.

4. **Formula handling**: Uses string representations of formulas (e.g., `"y ~ x1 + x2"`) similar to R's formula syntax.

## Citation

If you use this package, please cite the original R package:

```bibtex
@software{callaway2024bmisc,
  author = {Callaway, Brantly},
  title = {BMisc: Miscellaneous Functions for Panel Data, Quantiles, and Printing Results},
  year = {2024},
  url = {https://github.com/bcallaway11/BMisc}
}
```

## License

GPL-2.0

## Contributing

Contributions are welcome! Please open an issue or submit a pull request on GitHub.
