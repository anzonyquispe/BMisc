"""
Panel data functions for BMisc.

This module provides functions for working with panel data, including:
- Balancing panels
- Converting between panel and cross-sectional formats
- Block bootstrap sampling
- Group and time period calculations
"""

from typing import List, Optional, Union
import warnings

import numpy as np
import pandas as pd


def make_balanced_panel(
    data: pd.DataFrame,
    idname: str,
    tname: str,
    return_copy: bool = True,
) -> pd.DataFrame:
    """
    Balance a Panel Data Set.

    This function drops observations from a DataFrame that are not part of
    a balanced panel data set (i.e., units that don't appear in all time periods).

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame used in function
    idname : str
        Name of the column containing the unique id
    tname : str
        Name of the column containing the time period
    return_copy : bool, optional
        If True, return a copy of the data. Default is True.

    Returns
    -------
    pd.DataFrame
        DataFrame that is a balanced panel

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> id = np.repeat(np.arange(1, 101), 2)
    >>> t = np.tile([1, 2], 100)
    >>> y = np.random.randn(200)
    >>> dta = pd.DataFrame({'id': id, 't': t, 'y': y})
    >>> dta = dta.drop(6)  # Drop 7th row to create unbalanced panel
    >>> dta = make_balanced_panel(dta, idname='id', tname='t')
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if return_copy:
        data = data.copy()

    nt = data[tname].nunique()

    # Count observations per id
    id_counts = data.groupby(idname).size()

    # Keep only ids that appear in all time periods
    balanced_ids = id_counts[id_counts == nt].index

    return data[data[idname].isin(balanced_ids)].reset_index(drop=True)


def panel2cs(
    data: pd.DataFrame,
    timevars: Union[str, List[str]],
    idname: str,
    tname: str,
) -> pd.DataFrame:
    """
    Panel Data to Repeated Cross Sections.

    Takes a 2 period dataset and turns it into a cross sectional dataset.
    The data includes the change in time varying variables between the
    time periods.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame used in function
    timevars : str or list of str
        Name(s) of variables to keep from period 2
    idname : str
        Name of the column containing the unique id
    tname : str
        Name of the column containing the time period

    Returns
    -------
    pd.DataFrame
        Cross-sectional data from first period with outcomes from second period

    Note
    ----
    This is a legacy function. Consider using panel2cs2 for better performance.
    """
    if len(data[tname].unique()) != 2:
        raise ValueError("panel2cs only works for 2 periods of panel data")

    # Balance the data
    data = make_balanced_panel(data, idname, tname)

    # Sort by id and time
    data = data.sort_values([idname, tname]).reset_index(drop=True)

    # Get time periods
    time_periods = sorted(data[tname].unique())
    t1, t2 = time_periods[0], time_periods[1]

    # Get data from first period
    df_t1 = data[data[tname] == t1].copy()

    # Get timevars from second period
    if isinstance(timevars, str):
        timevars = [timevars]

    df_t2 = data[data[tname] == t2][[idname] + timevars].copy()

    # Rename columns from t2
    rename_dict = {var: f"{var}_t1" for var in timevars}
    df_t2 = df_t2.rename(columns=rename_dict)

    # Merge
    result = df_t1.merge(df_t2, on=idname)

    # Calculate changes if 'y' is in timevars
    if "y" in timevars:
        result["yt1"] = result["y_t1"]
        result["dy"] = result["yt1"] - result["y"]

    return result


def panel2cs2(
    data: pd.DataFrame,
    yname: str,
    idname: str,
    tname: str,
    balance_panel: bool = True,
) -> pd.DataFrame:
    """
    Panel Data to Repeated Cross Sections (improved version).

    Takes a 2 period dataset and turns it into a cross sectional dataset.
    Returns the dataset from the first period with the outcome in the
    second period and the change in outcomes over time appended to it.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame used in function
    yname : str
        Name of outcome variable that can change over time
    idname : str
        Name of the column containing the unique id
    tname : str
        Name of the column containing the time period
    balance_panel : bool, optional
        Whether to ensure that panel is balanced. Default is True.

    Returns
    -------
    pd.DataFrame
        Data from first period with .y0, .y1, and .dy columns appended

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> id = np.repeat(np.arange(1, 101), 2)
    >>> t = np.tile([1, 2], 100)
    >>> y = np.random.randn(200)
    >>> dta = pd.DataFrame({'id': id, 't': t, 'y': y})
    >>> result = panel2cs2(dta, yname='y', idname='id', tname='t')
    """
    if len(data[tname].unique()) != 2:
        raise ValueError("panel2cs2 only works for 2 periods of panel data")

    if balance_panel:
        data = make_balanced_panel(data, idname, tname)

    # Sort by id and time
    data = data.sort_values([idname, tname]).reset_index(drop=True)

    # Use shift to get y1 (next period's outcome)
    data = data.copy()
    data[".y1"] = data.groupby(idname)[yname].shift(-1)
    data[".y0"] = data[yname]
    data[".dy"] = data[".y1"] - data[".y0"]

    # Keep only first period
    first_period = data[tname].min()
    result = data[data[tname] == first_period].copy()

    return result


def id2rownum(id_val, data: pd.DataFrame, idname: str) -> int:
    """
    Take particular id and convert to row number.

    Parameters
    ----------
    id_val : any
        A particular id value
    data : pd.DataFrame
        DataFrame
    idname : str
        Name of the id column

    Returns
    -------
    int
        Row number (0-indexed)
    """
    matches = data.index[data[idname] == id_val].tolist()
    if len(matches) == 0:
        raise ValueError(f"ID {id_val} not found in data")
    return matches[0]


def ids2rownum(ids, data: pd.DataFrame, idname: str) -> List[int]:
    """
    Convert Vector of ids into Vector of Row Numbers.

    Parameters
    ----------
    ids : array-like
        Vector of ids
    data : pd.DataFrame
        DataFrame
    idname : str
        Name of the id column

    Returns
    -------
    list
        List of row numbers (0-indexed)

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> ids = np.linspace(1, 1000, 100)
    >>> ids = ids[np.argsort(np.random.rand(100))]
    >>> df = pd.DataFrame({'id': ids})
    >>> row_nums = ids2rownum(df['id'].values, df, 'id')
    """
    return [id2rownum(id_val, data, idname) for id_val in ids]


def block_boot_sample(data: pd.DataFrame, idname: str) -> pd.DataFrame:
    """
    Block Bootstrap.

    Make draws of all observations with the same id in a panel data context.
    This is useful for bootstrapping with panel data.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame from which you want to bootstrap
    idname : str
        Column in data which contains an individual identifier

    Returns
    -------
    pd.DataFrame
        DataFrame bootstrapped from the original dataset with new ids

    Examples
    --------
    >>> import pandas as pd
    >>> # Assuming panel data with 'id' column
    >>> bbs = block_boot_sample(data, 'id')
    """
    unique_ids = data[idname].unique()
    n_ids = len(unique_ids)

    # Sample with replacement
    sampled_ids = np.random.choice(unique_ids, size=n_ids, replace=True)

    # Create new dataset
    dfs = []
    for new_id, old_id in enumerate(sampled_ids, start=1):
        df_subset = data[data[idname] == old_id].copy()
        df_subset[idname] = new_id
        dfs.append(df_subset)

    return pd.concat(dfs, ignore_index=True)


def cs2panel(
    cs1: pd.DataFrame, cs2: pd.DataFrame, yname: str
) -> np.ndarray:
    """
    Cross Section to Panel.

    Turn repeated cross sections data into panel data by imposing rank
    invariance. Does not require that the inputs have the same length.

    Parameters
    ----------
    cs1 : pd.DataFrame
        Data from the first cross section
    cs2 : pd.DataFrame
        Data from the second cross section
    yname : str
        Name of the variable to calculate difference for

    Returns
    -------
    np.ndarray
        The change in outcomes over time
    """
    n1, n2 = len(cs1), len(cs2)
    nu = min(n1, n2)

    if nu == n2:
        ut = cs2[yname].values
        ut = ut[np.argsort(-ut)]  # Sort largest to smallest
        ps = np.linspace(1, 0, len(ut))
        utmin1 = np.quantile(cs1[yname].values, ps)
    else:
        utmin1 = cs1[yname].values
        utmin1 = utmin1[np.argsort(-utmin1)]
        ps = np.linspace(1, 0, len(utmin1))
        ut = np.quantile(cs2[yname].values, ps)

    return ut - utmin1


def subsample(
    dta: pd.DataFrame,
    idname: str,
    tname: str,
    keepids: Optional[np.ndarray] = None,
    nkeep: Optional[int] = None,
) -> pd.DataFrame:
    """
    Subsample of Observations from Panel Data.

    Returns a subsample of a panel data set; drops all observations
    that are not in keepids.

    Parameters
    ----------
    dta : pd.DataFrame
        A balanced panel DataFrame
    idname : str
        Name of the id column
    tname : str
        Name of the time column
    keepids : array-like, optional
        Which ids to keep
    nkeep : int, optional
        How many ids to keep (only used if keepids is not set)

    Returns
    -------
    pd.DataFrame
        Subsampled DataFrame

    Examples
    --------
    >>> ss = subsample(data, 'id', 'year', nkeep=100)
    """
    ids = dta[idname].unique()

    if keepids is None:
        if nkeep is None:
            nkeep = len(ids)
        keepids = np.random.choice(ids, size=nkeep, replace=False)

    return dta[dta[idname].isin(keepids)].copy()


def _get_group_inner(df: pd.DataFrame, tname: str, treatname: str) -> int:
    """Helper function to calculate group for a single unit."""
    if (df[treatname] == 0).all():
        return 0
    return int(df.loc[df[treatname] > 0, tname].iloc[0])


def get_group(
    df: pd.DataFrame, idname: str, tname: str, treatname: str
) -> np.ndarray:
    """
    Get Group.

    Calculate a unit's group in a panel data setting with a binary treatment
    and staggered treatment adoption.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    tname : str
        Name of the time column
    treatname : str
        Name of the treatment indicator column

    Returns
    -------
    np.ndarray
        Vector of group values for each observation
    """
    groups = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_group_inner(x, tname, treatname)] * len(x),
            index=x.index
        )
    )
    return groups.values.flatten()


def _get_YiGmin1_inner(
    df: pd.DataFrame, yname: str, tname: str, gname: str
) -> float:
    """Helper for get_YiGmin1."""
    maxT = df[tname].max()
    this_group = df[gname].unique()[0]
    if this_group == 0:
        return float(df.loc[df[tname] == maxT, yname].iloc[0])
    else:
        return float(df.loc[df[tname] == (this_group - 1), yname].iloc[0])


def get_YiGmin1(
    df: pd.DataFrame, idname: str, yname: str, tname: str, gname: str
) -> np.ndarray:
    """
    Get outcome in the period right before treatment.

    For units that do not participate in treatment (group==0), they are
    assigned their outcome in the last period.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column
    gname : str
        Name of the group column

    Returns
    -------
    np.ndarray
        Vector of outcomes in period G-1
    """
    result = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_YiGmin1_inner(x, yname, tname, gname)] * len(x),
            index=x.index
        )
    )
    return result.values.flatten()


def _get_Yi1_inner(df: pd.DataFrame, yname: str, tname: str) -> float:
    """Helper for get_Yi1."""
    minT = df[tname].min()
    return float(df.loc[df[tname] == minT, yname].iloc[0])


def get_Yi1(
    df: pd.DataFrame, idname: str, yname: str, tname: str, gname: str
) -> np.ndarray:
    """
    Get outcome in the first time period.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column
    gname : str
        Name of the group column (not used but kept for API consistency)

    Returns
    -------
    np.ndarray
        Vector of outcomes in first period
    """
    result = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_Yi1_inner(x, yname, tname)] * len(x),
            index=x.index
        )
    )
    return result.values.flatten()


def _get_Yit_inner(df: pd.DataFrame, tp: int, yname: str, tname: str) -> float:
    """Helper for get_Yit."""
    return float(df.loc[df[tname] == tp, yname].iloc[0])


def get_Yit(
    df: pd.DataFrame, tp: int, idname: str, yname: str, tname: str
) -> np.ndarray:
    """
    Get outcome in a particular time period.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    tp : int
        The time period
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column

    Returns
    -------
    np.ndarray
        Vector of outcomes in period tp
    """
    result = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_Yit_inner(x, tp, yname, tname)] * len(x),
            index=x.index
        )
    )
    return result.values.flatten()


def _get_Yibar_inner(df: pd.DataFrame, yname: str) -> float:
    """Helper for get_Yibar."""
    return float(df[yname].mean())


def get_Yibar(df: pd.DataFrame, idname: str, yname: str) -> np.ndarray:
    """
    Get average outcome across all time periods.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column

    Returns
    -------
    np.ndarray
        Vector of average outcomes
    """
    result = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_Yibar_inner(x, yname)] * len(x),
            index=x.index
        )
    )
    return result.values.flatten()


def _get_Yibar_pre_inner(
    df: pd.DataFrame, yname: str, tname: str, gname: str
) -> float:
    """Helper for get_Yibar_pre."""
    this_group = df[gname].unique()[0]
    if this_group == 0:
        return float(df[yname].mean())
    else:
        return float(df.loc[df[tname] < this_group, yname].mean())


def get_Yibar_pre(
    df: pd.DataFrame, idname: str, yname: str, tname: str, gname: str
) -> np.ndarray:
    """
    Get average outcome in pre-treatment periods.

    For units that do not participate in treatment (group==0), the function
    calculates their overall average outcome.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column
    gname : str
        Name of the group column

    Returns
    -------
    np.ndarray
        Vector of pre-treatment average outcomes
    """
    result = df.groupby(idname).apply(
        lambda x: pd.Series(
            [_get_Yibar_pre_inner(x, yname, tname, gname)] * len(x),
            index=x.index
        )
    )
    return result.values.flatten()


def get_lagYi(
    df: pd.DataFrame, idname: str, yname: str, tname: str, nlags: int = 1
) -> np.ndarray:
    """
    Calculate lagged outcomes.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column
    nlags : int, optional
        Number of periods to lag. Default is 1.

    Returns
    -------
    np.ndarray
        Vector of lagged outcomes (with NaN for first observation per unit)
    """
    df = df.sort_values([idname, tname])
    return df.groupby(idname)[yname].shift(nlags).values


def get_first_difference(
    df: pd.DataFrame, idname: str, yname: str, tname: str
) -> np.ndarray:
    """
    Calculate first differences.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    yname : str
        Name of the outcome column
    tname : str
        Name of the time column

    Returns
    -------
    np.ndarray
        Vector of first differences (with NaN for first observation per unit)
    """
    lag = get_lagYi(df, idname, yname, tname)
    df_sorted = df.sort_values([idname, tname])
    return df_sorted[yname].values - lag


def time_invariant_to_panel(
    x: np.ndarray,
    df: pd.DataFrame,
    idname: str,
    balanced_panel: bool = True,
) -> np.ndarray:
    """
    Expand time-invariant variable to panel format.

    Parameters
    ----------
    x : np.ndarray
        Vector of length equal to the number of unique ids
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    balanced_panel : bool, optional
        Whether the panel is balanced. Default is True.

    Returns
    -------
    np.ndarray
        Vector of length equal to number of rows in df
    """
    unique_ids = df[idname].unique()
    if len(x) != len(unique_ids):
        raise ValueError("Length of x must equal number of unique ids")

    if balanced_panel:
        n_per_id = len(df) // len(unique_ids)
        return np.repeat(x, n_per_id)
    else:
        x_map = dict(zip(unique_ids, x))
        return df[idname].map(x_map).values


def _check_staggered_inner(df: pd.DataFrame, treatname: str) -> bool:
    """Helper to check if treatment is staggered for a single unit."""
    treat_vals = df[treatname].values
    if len(np.unique(treat_vals)) > 2:
        return False
    if np.any(np.diff(treat_vals) < 0):
        return False
    return True


def check_staggered(df: pd.DataFrame, idname: str, treatname: str) -> bool:
    """
    Check if treatment is staggered.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame
    idname : str
        Name of the id column
    treatname : str
        Name of the treatment column

    Returns
    -------
    bool
        True if treatment is staggered
    """
    return df.groupby(idname).apply(
        lambda x: _check_staggered_inner(x, treatname)
    ).all()


def _t2orig_inner(t: int, original_time_periods: np.ndarray) -> int:
    """Helper to convert new time to original time."""
    new_periods = np.arange(1, len(original_time_periods) + 1)
    combined_orig = np.append(original_time_periods, 0)
    combined_new = np.append(new_periods, 0)
    idx = np.where(combined_new == t)[0]
    if len(idx) == 0:
        raise ValueError(f"Time period {t} not found")
    return int(combined_orig[idx[0]])


def _orig2t_inner(orig: int, original_time_periods: np.ndarray) -> int:
    """Helper to convert original time to new time."""
    new_periods = np.arange(1, len(original_time_periods) + 1)
    combined_orig = np.append(original_time_periods, 0)
    combined_new = np.append(new_periods, 0)
    idx = np.where(combined_orig == orig)[0]
    if len(idx) == 0:
        raise ValueError(f"Original time period {orig} not found")
    return int(combined_new[idx[0]])


def t2orig(
    t: Union[int, np.ndarray], original_time_periods: np.ndarray
) -> Union[int, np.ndarray]:
    """
    Convert new time periods to original time periods.

    Parameters
    ----------
    t : int or np.ndarray
        New time period(s) to convert
    original_time_periods : np.ndarray
        Array of original time periods

    Returns
    -------
    int or np.ndarray
        Original time period(s)
    """
    diffs = np.unique(np.diff(original_time_periods))
    if len(diffs) > 1:
        warnings.warn(
            "original_time_periods are unequally spaced, "
            "some downstream functions may not work as expected."
        )

    if np.isscalar(t):
        return _t2orig_inner(t, original_time_periods)
    return np.array([_t2orig_inner(ti, original_time_periods) for ti in t])


def orig2t(
    orig: Union[int, np.ndarray], original_time_periods: np.ndarray
) -> Union[int, np.ndarray]:
    """
    Convert original time periods to new time periods.

    Parameters
    ----------
    orig : int or np.ndarray
        Original time period(s) to convert
    original_time_periods : np.ndarray
        Array of original time periods

    Returns
    -------
    int or np.ndarray
        New time period(s) (1 to T)
    """
    diffs = np.unique(np.diff(original_time_periods))
    if len(diffs) > 1:
        warnings.warn(
            "original_time_periods are unequally spaced, "
            "some downstream functions may not work as expected."
        )

    if np.isscalar(orig):
        return _orig2t_inner(orig, original_time_periods)
    return np.array([_orig2t_inner(o, original_time_periods) for o in orig])
