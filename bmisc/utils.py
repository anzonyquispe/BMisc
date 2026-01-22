"""
Utility functions for BMisc.

This module provides miscellaneous utility functions including:
- Comparing variables across groups
- List manipulation
- Matrix operations
- Principal components for panel data
"""

import glob
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg


def compare_binary(
    x: str,
    on: str,
    dta: pd.DataFrame,
    w: Optional[np.ndarray] = None,
    report: str = "diff",
) -> np.ndarray:
    """
    Compare Variables across Groups.

    Takes a variable and runs bivariate regression of x on a binary treatment
    variable for summary statistics.

    Parameters
    ----------
    x : str
        Variable name to compare
    on : str
        Binary grouping variable name
    dta : pd.DataFrame
        The data
    w : np.ndarray, optional
        Weights. Default is equal weights.
    report : str, optional
        Type of report: 'diff', 'levels', or 'both'. Default is 'diff'.

    Returns
    -------
    np.ndarray
        Array with comparison results:
        - 'diff'/'levels': [mean_treated, mean_control, significant]
        - 'both': [mean_treated, mean_control, difference, p_value]

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> dta = pd.DataFrame({
    ...     'x': np.random.randn(100),
    ...     'treat': np.random.choice([0, 1], 100)
    ... })
    >>> compare_binary('x', 'treat', dta)
    """
    import statsmodels.api as sm

    if w is None:
        w = np.ones(len(dta))

    # Handle factor/categorical variables
    if dta[x].dtype == "category" or dta[x].dtype == object:
        dummies = pd.get_dummies(dta[x], prefix=x, drop_first=False)
        results = []
        for col in dummies.columns:
            result = _compare_binary_inner(col, on, dummies.assign(**{on: dta[on]}), w, report)
            results.append(result)
        return np.array(results)

    return _compare_binary_inner(x, on, dta, w, report)


def _compare_binary_inner(
    x: str,
    on: str,
    dta: pd.DataFrame,
    w: np.ndarray,
    report: str,
) -> np.ndarray:
    """Inner function for compare_binary."""
    import statsmodels.api as sm

    y = dta[x].values
    X = sm.add_constant(dta[on].values)

    model = sm.WLS(y, X, weights=w)
    results = model.fit()

    intercept = results.params[0]  # Mean of control group
    coef = results.params[1]  # Difference
    tstat = results.tvalues[1]
    pval = results.pvalues[1]

    mean_treated = intercept + coef
    mean_control = intercept
    significant = 1 if abs(tstat) > 1.96 else 0

    if report == "diff" or report == "levels":
        return np.array([mean_treated, mean_control, significant])
    elif report == "both":
        return np.array([mean_treated, mean_control, coef, round(pval, 3)])
    else:
        raise ValueError(f"Unknown report type: {report}")


def get_list_element(
    listolists: List[Any], whichone: Union[int, str] = 0
) -> List[Any]:
    """
    Return Particular Element from Each Element in a List.

    Parameters
    ----------
    listolists : list
        A list of lists or dicts
    whichone : int or str, optional
        Which item to get from each element. Default is 0.

    Returns
    -------
    list
        List of all the elements 'whichone' from each list

    Examples
    --------
    >>> lis = [{'x': -i, 'y': i**2} for i in range(1, 101)]
    >>> get_list_element(lis, 'x')[0]  # Should be -1
    -1
    """
    return [item[whichone] for item in listolists]


def source_all(folder: str) -> None:
    """
    Execute all Python files in a folder.

    Parameters
    ----------
    folder : str
        Path to a folder containing Python files

    Note
    ----
    This function is provided for API compatibility with R's BMisc.
    In Python, you typically use imports instead.
    """
    if not folder.endswith(os.sep):
        folder = folder + os.sep

    py_files = glob.glob(folder + "*.py")
    for f in py_files:
        exec(open(f).read(), globals())


def TorF(cond: np.ndarray, use_isTRUE: bool = False) -> np.ndarray:
    """
    Replace NA's with False in logical vector.

    Parameters
    ----------
    cond : np.ndarray
        A boolean array (may contain NaN/None)
    use_isTRUE : bool, optional
        Whether to use a stricter check. Default is False.

    Returns
    -------
    np.ndarray
        Boolean array with NaN replaced by False
    """
    cond = np.asarray(cond)

    if use_isTRUE:
        return np.array([x is True for x in cond])
    else:
        result = cond.copy()
        result[pd.isna(result)] = False
        return result.astype(bool)


def mv_mult(A: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Matrix-Vector Multiplication.

    Multiplies a matrix by a vector and returns a numeric vector.

    Parameters
    ----------
    A : np.ndarray
        An nxk matrix
    v : np.ndarray
        A vector (length k)

    Returns
    -------
    np.ndarray
        A numeric vector of length n

    Examples
    --------
    >>> A = np.arange(1, 10).reshape(3, 3)
    >>> v = np.array([2, 4, 6])
    >>> mv_mult(A, v)
    array([28, 40, 52])
    """
    return A @ v


def drop_collinear(matrix: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """
    Drop collinear columns from a matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Matrix to check for collinearity

    Returns
    -------
    tuple
        (cleaned_matrix, dropped_indices)
        - cleaned_matrix: Matrix with collinear columns removed
        - dropped_indices: Indices of columns that were removed

    Note
    ----
    Uses QR decomposition to identify linearly dependent columns.
    """
    import warnings

    # Use QR decomposition with pivoting
    Q, R, P = linalg.qr(matrix, pivoting=True)

    # Determine rank
    tol = 1e-10 * max(matrix.shape) * np.abs(R).max()
    rank = np.sum(np.abs(np.diag(R)) > tol)

    # Identify columns to keep
    keep_cols = P[:rank]
    drop_cols = P[rank:]

    if len(drop_cols) > 0:
        if hasattr(matrix, "columns"):
            # DataFrame
            dropped_names = [matrix.columns[i] for i in drop_cols]
            warnings.warn(
                f"The following covariates were dropped due to collinearity: "
                f"{', '.join(dropped_names)}"
            )
        else:
            warnings.warn(
                f"Columns {list(drop_cols)} were dropped due to collinearity"
            )

    return matrix[:, keep_cols], list(drop_cols)


def get_principal_components(
    xformula: str,
    data: pd.DataFrame,
    idname: str,
    tname: str,
    n_components: Optional[int] = None,
    ret_wide: bool = False,
    ret_id: bool = False,
) -> pd.DataFrame:
    """
    Calculate unit-specific principal components from panel data.

    Parameters
    ----------
    xformula : str
        Formula specifying variables to use (e.g., "~ x1 + x2")
    data : pd.DataFrame
        Panel data
    idname : str
        Name of the id column
    tname : str
        Name of the time column
    n_components : int, optional
        Number of principal components to retain. Default is all.
    ret_wide : bool, optional
        If True, return wide format (n rows). If False, return long (nT rows).
        Default is False.
    ret_id : bool, optional
        If True, include id column in output. Default is False.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the principal components
    """
    from sklearn.decomposition import PCA

    from .formula import rhs_vars

    # Get variable names from formula
    var_names = rhs_vars(xformula)

    nperiods = data[tname].nunique()
    unique_ids = data[idname].unique()

    if n_components is None:
        n_components = nperiods

    pc_dfs = []

    for var in var_names:
        # Pivot to wide format for this variable
        wide = data.pivot(index=idname, columns=tname, values=var)
        wide = wide.fillna(0)  # Handle missing values

        # Run PCA
        pca = PCA(n_components=n_components)
        pc_values = pca.fit_transform(wide.values)

        # Create DataFrame with PC columns
        pc_cols = {f"{var}_PC{i+1}": pc_values[:, i] for i in range(n_components)}
        pc_df = pd.DataFrame(pc_cols, index=wide.index)
        pc_dfs.append(pc_df)

    # Combine all PCs
    result = pd.concat(pc_dfs, axis=1)

    if ret_id:
        result = result.reset_index()
    else:
        result = result.reset_index(drop=True)

    if not ret_wide:
        # Expand to long format
        if ret_id:
            id_col = result[idname]
            result = result.drop(columns=[idname])
            result = pd.DataFrame(
                np.repeat(result.values, nperiods, axis=0),
                columns=result.columns
            )
            result[idname] = np.repeat(id_col.values, nperiods)
        else:
            result = pd.DataFrame(
                np.repeat(result.values, nperiods, axis=0),
                columns=result.columns
            )

    return result


def weighted_combine_list(
    l: List[Union[np.ndarray, float]],
    w: np.ndarray,
    normalize_weights: bool = True,
) -> Union[np.ndarray, float]:
    """
    Weighted combination of list elements.

    Takes a list of vectors or matrices and computes a weighted average.

    Parameters
    ----------
    l : list
        List containing vectors or matrices of the same dimension
    w : np.ndarray
        Vector of weights (same length as l)
    normalize_weights : bool, optional
        Whether to force weights to sum to 1. Default is True.

    Returns
    -------
    np.ndarray or float
        Weighted average of all elements

    Examples
    --------
    >>> l = [np.array([1, 2, 3]), np.array([4, 5, 6])]
    >>> w = np.array([0.3, 0.7])
    >>> weighted_combine_list(l, w)
    array([3.1, 4.1, 5.1])
    """
    if not isinstance(l, list):
        raise TypeError("l should be a list")

    if not isinstance(w, np.ndarray):
        w = np.asarray(w)

    if len(l) != len(w):
        raise ValueError("l and w should have the same length")

    # Check that all elements have the same shape
    shapes = [np.asarray(item).shape for item in l]
    if len(set(shapes)) > 1:
        raise ValueError("All elements of l should have the same shape")

    if normalize_weights:
        w = w / np.sum(w)

    result = sum(np.asarray(item) * weight for item, weight in zip(l, w))
    return result
