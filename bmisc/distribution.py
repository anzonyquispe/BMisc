"""
Distribution and quantile functions for BMisc.

This module provides functions for working with distribution functions:
- Creating distribution functions from data
- Inverting ECDFs to get quantile functions
- Combining distribution functions
- Weighted quantiles and statistics
"""

from typing import Callable, List, Optional, Union

import numpy as np
from scipy import interpolate, optimize


class ECDF:
    """
    Empirical Cumulative Distribution Function.

    A callable class that represents an ECDF, similar to R's ecdf class.

    Parameters
    ----------
    x : np.ndarray
        Sorted values of the random variable
    Fx : np.ndarray
        Corresponding CDF values
    method : str, optional
        Interpolation method: 'constant' (step function) or 'linear'.
        Default is 'constant'.

    Attributes
    ----------
    x : np.ndarray
        The knots (x values)
    Fx : np.ndarray
        The CDF values at the knots
    nobs : int
        Number of observations
    """

    def __init__(
        self,
        x: np.ndarray,
        Fx: np.ndarray,
        method: str = "constant",
    ):
        self.x = np.asarray(x)
        self.Fx = np.asarray(Fx)
        self.nobs = len(x)
        self.method = method

        if method == "constant":
            # Step function (like R's ecdf)
            self._interp = interpolate.interp1d(
                self.x,
                self.Fx,
                kind="previous",
                bounds_error=False,
                fill_value=(0.0, 1.0),
            )
        else:
            # Linear interpolation
            self._interp = interpolate.interp1d(
                self.x,
                self.Fx,
                kind="linear",
                bounds_error=False,
                fill_value=(0.0, 1.0),
            )

    def __call__(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate the ECDF at x."""
        result = self._interp(x)
        # Handle scalar input
        if np.isscalar(x):
            return float(result)
        return result

    def knots(self) -> np.ndarray:
        """Return the knots (x values) of the ECDF."""
        return self.x.copy()

    def __repr__(self) -> str:
        return f"ECDF(nobs={self.nobs})"


def make_dist(
    x: np.ndarray,
    Fx: np.ndarray,
    sorted: bool = False,
    rearrange: bool = False,
    force01: bool = False,
    method: str = "constant",
) -> ECDF:
    """
    Make a Distribution Function.

    Turn vectors of values and their distribution function values into an ECDF.
    Vectors should be the same length and both increasing.

    Parameters
    ----------
    x : np.ndarray
        Vector of values
    Fx : np.ndarray
        Vector of the distribution function values
    sorted : bool, optional
        Whether x is already sorted. Default is False.
    rearrange : bool, optional
        Whether to monotonize the distribution function. Default is False.
    force01 : bool, optional
        Whether to force Fx values to be between 0 and 1. Default is False.
    method : str, optional
        Interpolation method: 'constant' or 'linear'. Default is 'constant'.

    Returns
    -------
    ECDF
        An ECDF object

    Examples
    --------
    >>> import numpy as np
    >>> y = np.sort(np.random.randn(100))
    >>> u = np.sort(np.random.rand(100))
    >>> F = make_dist(y, u)
    """
    x = np.asarray(x)
    Fx = np.asarray(Fx)

    if not sorted:
        sort_idx = np.argsort(x)
        x = x[sort_idx]
        Fx = Fx[sort_idx]

    if force01:
        Fx = np.clip(Fx, 0, 1)

    if rearrange:
        Fx = np.sort(Fx)

    return ECDF(x, Fx, method=method)


class StepFun:
    """
    Step function class for quantile functions.

    Similar to R's stepfun class.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        """
        Parameters
        ----------
        x : np.ndarray
            Jump points (length n)
        y : np.ndarray
            Function values (length n+1, includes value before first jump)
        """
        self.x = np.asarray(x)
        self.y = np.asarray(y)

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate the step function at t."""
        t = np.atleast_1d(t)
        result = np.zeros_like(t, dtype=float)

        for i, ti in enumerate(t):
            if ti < self.x[0]:
                result[i] = self.y[0]
            else:
                idx = np.searchsorted(self.x, ti, side="right")
                result[i] = self.y[idx]

        if len(result) == 1:
            return float(result[0])
        return result

    def __repr__(self) -> str:
        return f"StepFun(n_jumps={len(self.x)})"


def invert_ecdf(df: ECDF) -> StepFun:
    """
    Invert ECDF to get quantile function.

    Take an ECDF object and invert it to get a step-quantile function.

    Parameters
    ----------
    df : ECDF
        An ECDF object

    Returns
    -------
    StepFun
        A step function representing the quantile function
    """
    q = df.knots()
    tau = df(q)

    # Add the first value at the beginning
    q_extended = np.concatenate([[q[0]], q])

    return StepFun(tau, q_extended)


def combine_ecdfs(
    y_seq: np.ndarray,
    dflist: List[ECDF],
    weights: Optional[np.ndarray] = None,
    **kwargs,
) -> ECDF:
    """
    Combine Two or More Distribution Functions.

    Combines distribution functions with given weights.

    Parameters
    ----------
    y_seq : np.ndarray
        Sequence of possible y values
    dflist : list of ECDF
        List of distribution functions to combine
    weights : np.ndarray, optional
        Vector of weights for each distribution function.
        If not provided, equal weight is given to each.
    **kwargs
        Additional arguments passed to make_dist

    Returns
    -------
    ECDF
        Combined distribution function

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.randn(100)
    >>> y = np.random.randn(100) + 1
    >>> from scipy.stats import ecdf as scipy_ecdf
    >>> # Create ECDFs
    >>> Fx = make_dist(np.sort(x), np.linspace(0, 1, 100))
    >>> Fy = make_dist(np.sort(y), np.linspace(0, 1, 100))
    >>> both = combine_ecdfs(np.linspace(-2, 3, 50), [Fx, Fy])
    """
    if weights is None:
        weights = np.ones(len(dflist)) / len(dflist)

    weights = np.asarray(weights)
    y_seq = np.sort(y_seq)

    # Evaluate each distribution function at y_seq
    df_vals_list = [df(y_seq) for df in dflist]
    df_vals_mat = np.column_stack(df_vals_list)

    # Weight and sum
    df_vals = np.sum(df_vals_mat * weights, axis=1)

    return make_dist(y_seq, df_vals, sorted=True, **kwargs)


def checkfun(a: np.ndarray, tau: float) -> np.ndarray:
    """
    Check Function.

    The check function used for optimizing to get quantiles.

    Parameters
    ----------
    a : np.ndarray
        Vector to compute quantiles for
    tau : float
        Quantile level between 0 and 1 (e.g., 0.5 for median)

    Returns
    -------
    np.ndarray
        Check function values

    Examples
    --------
    >>> x = np.random.randn(100)
    >>> # The value minimizing checkfun at tau=0.5 should be near 0
    >>> x[np.argmin(checkfun(x, 0.5))]
    """
    a = np.asarray(a)
    return a * (tau - (a <= 0).astype(float))


def weighted_checkfun(
    q: float, cvec: np.ndarray, tau: float, weights: np.ndarray
) -> float:
    """
    Weighted Check Function.

    Parameters
    ----------
    q : float
        The value to check
    cvec : np.ndarray
        Vector of data to compute quantiles for
    tau : float
        Quantile level between 0 and 1
    weights : np.ndarray
        The weights (will be normalized to sum to 1)

    Returns
    -------
    float
        Weighted check function value
    """
    return float(np.mean(weights * checkfun(cvec - q, tau)))


def _weighted_quantile_inner(
    tau: float,
    cvec: np.ndarray,
    weights: Optional[np.ndarray] = None,
    norm: bool = True,
) -> float:
    """Inner function to compute a single weighted quantile."""
    if weights is None:
        weights = np.ones_like(cvec)

    weights = np.asarray(weights, dtype=float)
    if norm:
        weights = weights / np.mean(weights)

    result = optimize.minimize_scalar(
        weighted_checkfun,
        bounds=(np.min(cvec), np.max(cvec)),
        method="bounded",
        args=(cvec, tau, weights),
    )
    return result.x


def weighted_quantile(
    tau: Union[float, np.ndarray],
    cvec: np.ndarray,
    weights: Optional[np.ndarray] = None,
    norm: bool = True,
) -> Union[float, np.ndarray]:
    """
    Weighted Quantile.

    Function to recover quantiles of a vector with weights.

    Parameters
    ----------
    tau : float or np.ndarray
        Quantile level(s) between 0 and 1
    cvec : np.ndarray
        Vector to compute quantiles for
    weights : np.ndarray, optional
        The weights (will be normalized to have mean 1 if norm=True)
    norm : bool, optional
        Whether to normalize weights. Default is True.

    Returns
    -------
    float or np.ndarray
        Quantile value(s)
    """
    if np.isscalar(tau):
        return _weighted_quantile_inner(tau, cvec, weights, norm)

    tau = np.asarray(tau)
    return np.array(
        [_weighted_quantile_inner(t, cvec, weights, norm) for t in tau]
    )


def weighted_mean(
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    norm: bool = True,
) -> float:
    """
    Weighted Mean.

    Get the mean applying some weights.

    Parameters
    ----------
    y : np.ndarray
        Vector to compute the mean for
    weights : np.ndarray, optional
        Vector of weights. If None, returns unweighted mean.
    norm : bool, optional
        Whether to normalize weights. Default is True.

    Returns
    -------
    float
        The weighted mean
    """
    if weights is None:
        return float(np.mean(y))

    weights = np.asarray(weights, dtype=float)
    if norm:
        weights = weights / np.mean(weights)

    return float(np.mean(weights * y))


def weighted_ecdf(
    y: np.ndarray,
    y_seq: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    norm: bool = True,
) -> ECDF:
    """
    Weighted Distribution Function.

    Get a distribution function from a vector of values after applying
    some weights.

    Parameters
    ----------
    y : np.ndarray
        Vector to compute the distribution for
    y_seq : np.ndarray, optional
        Vector of values at which to compute the distribution.
        Default is all unique values of y.
    weights : np.ndarray, optional
        Vector of weights. If None, returns unweighted ECDF.
    norm : bool, optional
        Whether to normalize weights. Default is True.

    Returns
    -------
    ECDF
        Weighted empirical CDF
    """
    y = np.asarray(y)

    if weights is None:
        weights = np.ones_like(y, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    if norm:
        weights = weights / np.mean(weights)

    if y_seq is None:
        y_seq = np.unique(y)
        y_seq = np.sort(y_seq)

    dvals = np.array([np.mean(weights * (y <= x)) for x in y_seq])

    return make_dist(y_seq, dvals, sorted=True)
