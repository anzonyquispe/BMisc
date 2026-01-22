"""
Bootstrap functions for BMisc.

This module provides fast bootstrap methods, particularly the multiplier
bootstrap which is useful for inference in econometrics applications.

The functions use Numba for JIT compilation to achieve performance
comparable to the original C++/Rcpp implementation.
"""

import numpy as np
from numba import jit, prange


@jit(nopython=True, cache=True)
def _fill_rademacher(n: int) -> np.ndarray:
    """
    Generate Rademacher random variables.

    Rademacher variables take values +1 or -1 with equal probability.
    This implementation uses bit manipulation for efficiency.

    Parameters
    ----------
    n : int
        Number of random variables to generate

    Returns
    -------
    np.ndarray
        Array of n Rademacher random variables
    """
    result = np.empty(n, dtype=np.float64)

    # Number of integers needed (31 bits per integer)
    num_integers = int(np.ceil(n / 31.0))

    k = 0
    for i in range(num_integers):
        # Generate random integer
        curr = np.random.randint(0, 2147483647)

        # Extract bits
        for j in range(30, -1, -1):
            if k >= n:
                break
            bit = (curr >> j) & 1
            result[k] = bit * 2 - 1
            k += 1

    return result


@jit(nopython=True, parallel=True, cache=True)
def element_wise_mult(U: np.ndarray, inf_func: np.ndarray) -> np.ndarray:
    """
    Element-wise multiplication for multiplier bootstrap.

    Takes two matrices of dimension nxB and nxk and returns a Bxk matrix
    that comes from element-wise multiplication of every column in the
    first matrix times the entire second matrix and then averaging over
    the n-dimension.

    This is equivalent to (but faster than):
    ```python
    np.array([np.sqrt(n) * np.mean(U[:, b:b+1] * inf_func, axis=0)
              for b in range(B)])
    ```

    This function is particularly useful for fast computations using
    the multiplier bootstrap.

    Parameters
    ----------
    U : np.ndarray
        nxB matrix (e.g., Rademacher weights for B bootstrap iterations)
    inf_func : np.ndarray
        nxk matrix (e.g., influence function for different parameter estimates)

    Returns
    -------
    np.ndarray
        Bxk matrix of bootstrap results

    Examples
    --------
    >>> import numpy as np
    >>> n, B, k = 1000, 500, 10
    >>> U = np.random.choice([-1, 1], size=(n, B)).astype(float)
    >>> inf_func = np.random.randn(n, k)
    >>> result = element_wise_mult(U, inf_func)
    >>> result.shape
    (500, 10)
    """
    n = U.shape[0]
    B = U.shape[1]
    K = inf_func.shape[1]

    outMat = np.empty((B, K), dtype=np.float64)

    for b in prange(B):
        Ub = U[:, b]
        for k in range(K):
            inner_sum = 0.0
            for i in range(n):
                inner_sum += inf_func[i, k] * Ub[i]
            outMat[b, k] = inner_sum / n

    return outMat


@jit(nopython=True, parallel=True, cache=True)
def multiplier_bootstrap(inf_func: np.ndarray, biters: int) -> np.ndarray:
    """
    Multiplier Bootstrap.

    Takes an influence function (an nxk matrix) and the number of bootstrap
    iterations and returns a Bxk matrix of bootstrap results. This function
    uses Rademacher weights.

    Parameters
    ----------
    inf_func : np.ndarray
        nxk matrix containing the influence function for different
        parameter estimates
    biters : int
        Number of bootstrap iterations

    Returns
    -------
    np.ndarray
        biters x k matrix of bootstrap results

    Examples
    --------
    >>> import numpy as np
    >>> n, k = 1000, 5
    >>> inf_func = np.random.randn(n, k)
    >>> boot_results = multiplier_bootstrap(inf_func, 1000)
    >>> boot_results.shape
    (1000, 5)

    Notes
    -----
    The multiplier bootstrap is a fast alternative to the standard bootstrap
    for computing standard errors and confidence intervals. It works by
    reweighting the influence function with random Rademacher weights
    (values of +1 or -1 with equal probability).

    For parameter estimates that can be written as sample averages of
    influence functions, the multiplier bootstrap provides valid inference
    under mild conditions.
    """
    n = inf_func.shape[0]
    K = inf_func.shape[1]

    outMat = np.empty((biters, K), dtype=np.float64)

    for b in prange(biters):
        # Generate Rademacher weights for this iteration
        Ub = np.empty(n, dtype=np.float64)
        num_integers = int(np.ceil(n / 31.0))
        k_idx = 0
        for i in range(num_integers):
            curr = np.random.randint(0, 2147483647)
            for j in range(30, -1, -1):
                if k_idx >= n:
                    break
                bit = (curr >> j) & 1
                Ub[k_idx] = bit * 2 - 1
                k_idx += 1

        # Compute bootstrap statistic
        for j in range(K):
            dot_prod = 0.0
            for i in range(n):
                dot_prod += inf_func[i, j] * Ub[i]
            outMat[b, j] = dot_prod / n

    return outMat


def multiplier_bootstrap_se(inf_func: np.ndarray, biters: int = 1000) -> np.ndarray:
    """
    Compute standard errors using the multiplier bootstrap.

    Parameters
    ----------
    inf_func : np.ndarray
        nxk matrix containing the influence function
    biters : int, optional
        Number of bootstrap iterations. Default is 1000.

    Returns
    -------
    np.ndarray
        Vector of k standard errors
    """
    boot_results = multiplier_bootstrap(inf_func, biters)
    return np.std(boot_results, axis=0)


def multiplier_bootstrap_ci(
    estimates: np.ndarray,
    inf_func: np.ndarray,
    biters: int = 1000,
    alpha: float = 0.05,
    method: str = "percentile",
) -> np.ndarray:
    """
    Compute confidence intervals using the multiplier bootstrap.

    Parameters
    ----------
    estimates : np.ndarray
        Vector of k point estimates
    inf_func : np.ndarray
        nxk matrix containing the influence function
    biters : int, optional
        Number of bootstrap iterations. Default is 1000.
    alpha : float, optional
        Significance level. Default is 0.05 (95% CI).
    method : str, optional
        Method for computing CI: 'percentile' or 'normal'. Default is 'percentile'.

    Returns
    -------
    np.ndarray
        kx2 matrix with lower and upper bounds
    """
    boot_results = multiplier_bootstrap(inf_func, biters)

    k = len(estimates)
    ci = np.zeros((k, 2))

    if method == "percentile":
        for j in range(k):
            ci[j, 0] = estimates[j] - np.quantile(boot_results[:, j], 1 - alpha / 2)
            ci[j, 1] = estimates[j] - np.quantile(boot_results[:, j], alpha / 2)
    elif method == "normal":
        se = np.std(boot_results, axis=0)
        from scipy import stats

        z = stats.norm.ppf(1 - alpha / 2)
        ci[:, 0] = estimates - z * se
        ci[:, 1] = estimates + z * se
    else:
        raise ValueError(f"Unknown method: {method}")

    return ci
