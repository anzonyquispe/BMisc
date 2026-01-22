"""
Unit tests for BMisc Python package.
"""

import numpy as np
import pandas as pd
import pytest


class TestPanelFunctions:
    """Tests for panel data functions."""

    def test_make_balanced_panel(self):
        """Test balancing a panel dataset."""
        from bmisc import make_balanced_panel

        # Create unbalanced panel
        id_col = np.repeat(np.arange(1, 101), 2)
        t_col = np.tile([1, 2], 100)
        y_col = np.random.randn(200)
        dta = pd.DataFrame({'id': id_col, 't': t_col, 'y': y_col})

        # Remove one observation to make it unbalanced
        dta = dta.drop(6)
        assert len(dta) == 199

        # Balance the panel
        balanced = make_balanced_panel(dta, idname='id', tname='t')

        # Check that it's now balanced
        assert len(balanced) == 198  # Lost 2 observations (both periods for id 4)
        assert balanced.groupby('id').size().nunique() == 1  # All ids have same count

    def test_panel2cs2(self):
        """Test converting panel to cross-section."""
        from bmisc import panel2cs2

        # Create balanced 2-period panel
        id_col = np.repeat(np.arange(1, 51), 2)
        t_col = np.tile([1, 2], 50)
        y_col = np.arange(100, dtype=float)
        dta = pd.DataFrame({'id': id_col, 't': t_col, 'y': y_col})

        result = panel2cs2(dta, yname='y', idname='id', tname='t')

        assert '.y0' in result.columns
        assert '.y1' in result.columns
        assert '.dy' in result.columns
        assert len(result) == 50  # Only first period observations

    def test_block_boot_sample(self):
        """Test block bootstrap sampling."""
        from bmisc import block_boot_sample

        id_col = np.repeat(np.arange(1, 11), 3)
        t_col = np.tile([1, 2, 3], 10)
        y_col = np.random.randn(30)
        dta = pd.DataFrame({'id': id_col, 't': t_col, 'y': y_col})

        boot_sample = block_boot_sample(dta, 'id')

        # Should have same structure
        assert len(boot_sample) == len(dta)
        assert boot_sample.groupby('id').size().nunique() == 1

    def test_get_lagYi(self):
        """Test lagged outcome calculation."""
        from bmisc import get_lagYi

        id_col = np.repeat([1, 2], 3)
        t_col = np.tile([1, 2, 3], 2)
        y_col = np.array([1, 2, 3, 4, 5, 6], dtype=float)
        dta = pd.DataFrame({'id': id_col, 't': t_col, 'y': y_col})

        lag = get_lagYi(dta, 'id', 'y', 't')

        assert np.isnan(lag[0])  # First obs for id 1 should be NaN
        assert lag[1] == 1  # Second obs for id 1 should be first value
        assert np.isnan(lag[3])  # First obs for id 2 should be NaN


class TestDistributionFunctions:
    """Tests for distribution functions."""

    def test_make_dist(self):
        """Test creating a distribution function."""
        from bmisc import make_dist

        y = np.sort(np.random.randn(100))
        Fx = np.linspace(0, 1, 100)
        F = make_dist(y, Fx, sorted=True)

        # Test that it's callable
        assert callable(F)

        # Test boundary conditions
        assert F(y[0] - 1) == 0.0
        assert F(y[-1] + 1) == 1.0

    def test_invert_ecdf(self):
        """Test inverting an ECDF."""
        from bmisc import make_dist, invert_ecdf

        y = np.sort(np.random.randn(100))
        Fx = np.linspace(0, 1, 100)
        F = make_dist(y, Fx, sorted=True)

        Q = invert_ecdf(F)

        # Test that median is approximately correct
        median_idx = 50
        assert abs(Q(0.5) - y[median_idx]) < 0.1

    def test_weighted_mean(self):
        """Test weighted mean calculation."""
        from bmisc import weighted_mean

        y = np.array([1.0, 2.0, 3.0])
        w = np.array([1.0, 1.0, 1.0])

        # Equal weights should give regular mean
        assert weighted_mean(y, w) == pytest.approx(2.0)

        # Unequal weights
        w2 = np.array([0.0, 0.0, 1.0])
        assert weighted_mean(y, w2) == pytest.approx(3.0)

    def test_weighted_quantile(self):
        """Test weighted quantile calculation."""
        from bmisc import weighted_quantile

        y = np.arange(1, 101, dtype=float)
        w = np.ones(100)

        median = weighted_quantile(0.5, y, w)
        assert 45 < median < 55  # Should be around 50

    def test_combine_ecdfs(self):
        """Test combining ECDFs."""
        from bmisc import make_dist, combine_ecdfs

        y1 = np.sort(np.random.randn(100))
        y2 = np.sort(np.random.randn(100) + 2)
        F1 = make_dist(y1, np.linspace(0, 1, 100), sorted=True)
        F2 = make_dist(y2, np.linspace(0, 1, 100), sorted=True)

        y_seq = np.linspace(-3, 5, 100)
        combined = combine_ecdfs(y_seq, [F1, F2])

        # Combined should be between the two
        assert callable(combined)


class TestFormulaFunctions:
    """Tests for formula manipulation functions."""

    def test_rhs_vars(self):
        """Test extracting RHS variables."""
        from bmisc import rhs_vars

        assert rhs_vars("y ~ x1 + x2") == ['x1', 'x2']
        assert rhs_vars("~ x1 + x2 + x3") == ['x1', 'x2', 'x3']
        assert rhs_vars("y ~ 1") == []

    def test_lhs_vars(self):
        """Test extracting LHS variable."""
        from bmisc import lhs_vars

        assert lhs_vars("y ~ x1 + x2") == 'y'
        assert lhs_vars("~ x1 + x2") is None

    def test_toformula(self):
        """Test creating formula from variable names."""
        from bmisc import toformula

        assert toformula("y", ["x1", "x2"]) == "y ~ x1 + x2"
        assert toformula("y", []) == "y ~ 1"
        assert toformula(None, ["x1", "x2"]) == "~ x1 + x2"

    def test_add_cov_to_formula(self):
        """Test adding covariates to formula."""
        from bmisc import add_cov_to_formula

        result = add_cov_to_formula(["w", "z"], "y ~ x")
        assert "w" in result
        assert "z" in result

    def test_drop_cov_from_formula(self):
        """Test dropping covariates from formula."""
        from bmisc import drop_cov_from_formula

        result = drop_cov_from_formula(["w", "z"], "y ~ x + w + z")
        assert "w" not in result
        assert "z" not in result
        assert "x" in result


class TestBootstrapFunctions:
    """Tests for bootstrap functions."""

    def test_multiplier_bootstrap(self):
        """Test multiplier bootstrap."""
        from bmisc import multiplier_bootstrap

        n, k = 100, 3
        inf_func = np.random.randn(n, k)
        biters = 500

        result = multiplier_bootstrap(inf_func, biters)

        assert result.shape == (biters, k)
        # Bootstrap means should be centered around 0
        assert np.abs(result.mean(axis=0)).max() < 0.5

    def test_element_wise_mult(self):
        """Test element-wise multiplication for bootstrap."""
        from bmisc import element_wise_mult

        n, B, k = 50, 100, 2
        U = np.random.choice([-1, 1], size=(n, B)).astype(float)
        inf_func = np.random.randn(n, k)

        result = element_wise_mult(U, inf_func)

        assert result.shape == (B, k)


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_TorF(self):
        """Test TorF function."""
        from bmisc import TorF

        cond = np.array([True, False, np.nan, True])
        result = TorF(cond)

        assert result[0] == True
        assert result[1] == False
        assert result[2] == False  # NaN converted to False
        assert result[3] == True

    def test_mv_mult(self):
        """Test matrix-vector multiplication."""
        from bmisc import mv_mult

        A = np.array([[1, 2], [3, 4], [5, 6]])
        v = np.array([1, 2])

        result = mv_mult(A, v)

        expected = np.array([5, 11, 17])
        np.testing.assert_array_equal(result, expected)

    def test_weighted_combine_list(self):
        """Test weighted combination of list elements."""
        from bmisc import weighted_combine_list

        l = [np.array([1, 2, 3]), np.array([4, 5, 6])]
        w = np.array([0.5, 0.5])

        result = weighted_combine_list(l, w)

        expected = np.array([2.5, 3.5, 4.5])
        np.testing.assert_array_almost_equal(result, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
