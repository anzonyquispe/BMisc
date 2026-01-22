"""
Formula manipulation functions for BMisc.

This module provides functions for working with formula-like specifications,
similar to R's formula objects. In Python, we use string representations.

A formula is represented as a string like "y ~ x1 + x2" or "~ x1 + x2".
"""

import re
from typing import List, Optional, Union


def rhs_vars(formula: str) -> List[str]:
    """
    Right-hand Side Variables.

    Take a formula string and return a list of the variables on the right-hand side.

    Parameters
    ----------
    formula : str
        A formula string (e.g., "y ~ x1 + x2" or "~ x1 + x2")

    Returns
    -------
    list of str
        List of variable names on the right-hand side

    Examples
    --------
    >>> rhs_vars("yvar ~ x1 + x2")
    ['x1', 'x2']
    >>> rhs_vars("y ~ x1 + I(x1**2)")
    ['x1', 'I(x1**2)']
    >>> rhs_vars("~ 1")
    []
    """
    formula = formula.strip()

    # Split on ~
    parts = formula.split("~")
    if len(parts) == 1:
        # No ~, treat entire string as RHS
        rhs = parts[0].strip()
    else:
        rhs = parts[1].strip()

    # Handle intercept-only model
    if rhs == "1" or rhs == "":
        return []

    # Split on + and strip whitespace
    # Handle special cases like I() that might contain +
    vars_list = _split_formula_terms(rhs)

    return [v.strip() for v in vars_list if v.strip() and v.strip() != "1"]


def _split_formula_terms(rhs: str) -> List[str]:
    """
    Split formula RHS into terms, handling nested parentheses.

    Parameters
    ----------
    rhs : str
        Right-hand side of formula

    Returns
    -------
    list of str
        List of terms
    """
    terms = []
    current_term = ""
    paren_depth = 0

    for char in rhs:
        if char == "(":
            paren_depth += 1
            current_term += char
        elif char == ")":
            paren_depth -= 1
            current_term += char
        elif char == "+" and paren_depth == 0:
            if current_term.strip():
                terms.append(current_term.strip())
            current_term = ""
        else:
            current_term += char

    if current_term.strip():
        terms.append(current_term.strip())

    return terms


def lhs_vars(formula: str) -> Optional[str]:
    """
    Left-hand Side Variables.

    Take a formula string and return the variable on the left-hand side.
    Returns None for a one-sided formula (e.g., "~ x1 + x2").

    Parameters
    ----------
    formula : str
        A formula string

    Returns
    -------
    str or None
        Variable name on the left-hand side, or None if one-sided

    Examples
    --------
    >>> lhs_vars("yvar ~ x1 + x2")
    'yvar'
    >>> lhs_vars("~ x1 + x2")
    None
    """
    formula = formula.strip()

    # Split on ~
    parts = formula.split("~")

    if len(parts) == 1:
        # No ~, no LHS
        return None

    lhs = parts[0].strip()
    if lhs == "":
        return None

    return lhs


def rhs(formula: str) -> str:
    """
    Right-hand Side of Formula.

    Take a formula and return the right-hand side as a one-sided formula.

    Parameters
    ----------
    formula : str
        A formula string

    Returns
    -------
    str
        A one-sided formula string

    Examples
    --------
    >>> rhs("yvar ~ x1 + x2")
    '~ x1 + x2'
    """
    vars_list = rhs_vars(formula)
    return toformula(None, vars_list)


def toformula(
    yname: Optional[str], xnames: Union[str, List[str]]
) -> str:
    """
    Variable Names to Formula.

    Take a name for a y variable and a list of names for x variables
    and turn them into a formula string.

    Parameters
    ----------
    yname : str or None
        Name of the y variable. Use None for one-sided formula.
    xnames : str or list of str
        Name(s) of x variables

    Returns
    -------
    str
        A formula string

    Examples
    --------
    >>> toformula("yvar", ["x1", "x2"])
    'yvar ~ x1 + x2'
    >>> toformula("yvar", [])
    'yvar ~ 1'
    >>> toformula(None, ["x1", "x2"])
    '~ x1 + x2'
    """
    if isinstance(xnames, str):
        xnames = [xnames]

    if len(xnames) == 0:
        xpart = "1"
    else:
        xpart = " + ".join(xnames)

    if yname is None or yname == "":
        return f"~ {xpart}"

    return f"{yname} ~ {xpart}"


def add_cov_to_formula(
    covs: Union[str, List[str]], formula: str
) -> str:
    """
    Add Covariates to a Formula.

    Parameters
    ----------
    covs : str or list of str
        Variable name(s) to add
    formula : str
        Formula to add covariates to

    Returns
    -------
    str
        Updated formula

    Examples
    --------
    >>> add_cov_to_formula(["w", "z"], "y ~ x")
    'y ~ x + w + z'
    >>> add_cov_to_formula("z", "~ x")
    '~ x + z'
    """
    if isinstance(covs, str):
        covs = [covs]

    vs = rhs_vars(formula)
    vs = vs + covs

    return toformula(lhs_vars(formula), vs)


def drop_cov_from_formula(
    covs: Union[str, List[str]], formula: str
) -> str:
    """
    Drop Covariates from a Formula.

    Parameters
    ----------
    covs : str or list of str
        Variable name(s) to drop
    formula : str
        Formula to drop covariates from

    Returns
    -------
    str
        Updated formula

    Examples
    --------
    >>> drop_cov_from_formula(["w", "z"], "y ~ x + w + z")
    'y ~ x'
    >>> drop_cov_from_formula("z", "y ~ x + w + z")
    'y ~ x + w'
    """
    if isinstance(covs, str):
        covs = [covs]

    vs = rhs_vars(formula)
    vs = [v for v in vs if v not in covs]

    return toformula(lhs_vars(formula), vs)


# Legacy aliases
rhs_vars_alias = rhs_vars
lhs_vars_alias = lhs_vars
addCovToFormla = add_cov_to_formula
dropCovFromFormla = drop_cov_from_formula
