"""
BMisc: Miscellaneous Functions for Panel Data, Quantiles, and Printing Results

A Python port of the R BMisc package by Brantly Callaway.

This package provides miscellaneous functions for:
- Working with panel data (balancing panels, converting formats, block bootstrap)
- Distribution functions and quantiles (creating, combining, inverting ECDFs)
- Weighted statistics (weighted mean, quantiles, ECDF)
- Formula manipulation (parsing left/right-hand side variables)
- Bootstrap methods (multiplier bootstrap, block bootstrap)
"""

__version__ = "1.4.8"
__author__ = "Brantly Callaway"

# Panel data functions
from .panel import (
    make_balanced_panel,
    panel2cs,
    panel2cs2,
    id2rownum,
    ids2rownum,
    block_boot_sample,
    cs2panel,
    subsample,
    get_group,
    get_YiGmin1,
    get_Yi1,
    get_Yit,
    get_Yibar,
    get_Yibar_pre,
    get_lagYi,
    get_first_difference,
    time_invariant_to_panel,
    check_staggered,
    t2orig,
    orig2t,
)

# Distribution functions
from .distribution import (
    make_dist,
    invert_ecdf,
    combine_ecdfs,
    checkfun,
    weighted_checkfun,
    weighted_quantile,
    weighted_mean,
    weighted_ecdf,
)

# Formula functions
from .formula import (
    rhs_vars,
    lhs_vars,
    rhs,
    toformula,
    add_cov_to_formula,
    drop_cov_from_formula,
)

# Bootstrap functions
from .bootstrap import (
    element_wise_mult,
    multiplier_bootstrap,
)

# Utility functions
from .utils import (
    compare_binary,
    get_list_element,
    source_all,
    TorF,
    mv_mult,
    drop_collinear,
    get_principal_components,
    weighted_combine_list,
)

# Legacy aliases for backwards compatibility
makeBalancedPanel = make_balanced_panel
blockBootSample = block_boot_sample
makeDist = make_dist
invertEcdf = invert_ecdf
combineDfs = combine_ecdfs
getWeightedQuantiles = weighted_quantile
getWeightedMean = weighted_mean
getWeightedDf = weighted_ecdf
compareBinary = compare_binary
getListElement = get_list_element

__all__ = [
    # Panel data
    "make_balanced_panel",
    "makeBalancedPanel",
    "panel2cs",
    "panel2cs2",
    "id2rownum",
    "ids2rownum",
    "block_boot_sample",
    "blockBootSample",
    "cs2panel",
    "subsample",
    "get_group",
    "get_YiGmin1",
    "get_Yi1",
    "get_Yit",
    "get_Yibar",
    "get_Yibar_pre",
    "get_lagYi",
    "get_first_difference",
    "time_invariant_to_panel",
    "check_staggered",
    "t2orig",
    "orig2t",
    # Distribution
    "make_dist",
    "makeDist",
    "invert_ecdf",
    "invertEcdf",
    "combine_ecdfs",
    "combineDfs",
    "checkfun",
    "weighted_checkfun",
    "weighted_quantile",
    "getWeightedQuantiles",
    "weighted_mean",
    "getWeightedMean",
    "weighted_ecdf",
    "getWeightedDf",
    # Formula
    "rhs_vars",
    "lhs_vars",
    "rhs",
    "toformula",
    "add_cov_to_formula",
    "drop_cov_from_formula",
    # Bootstrap
    "element_wise_mult",
    "multiplier_bootstrap",
    # Utils
    "compare_binary",
    "compareBinary",
    "get_list_element",
    "getListElement",
    "source_all",
    "TorF",
    "mv_mult",
    "drop_collinear",
    "get_principal_components",
    "weighted_combine_list",
]
