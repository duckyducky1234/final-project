"""
Unit Tests for Violation Refactor Module
=========================================
Tests all validation functions with edge cases.

Run with: pytest tests/test_violation_refactor.py -v

Author: Data Science Team
Date: 2026-01-17
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from validation.violation_refactor import (
    clean_columns,
    build_balance_bounds,
    avg_outside_bounds,
    tenure_rules,
    detect_tenure_unit,
    termdeposit_negative_rules,
    apply_all_rules,
)


class TestCleanColumns:
    """Tests for clean_columns function"""
    
    def test_bom_removal(self):
        """Test BOM character removal from column names"""
        df = pd.DataFrame({'\ufeffColumn1': [1, 2], 'Column2': [3, 4]})
        cleaned_df, log = clean_columns(df)
        
        assert 'Column1' in cleaned_df.columns
        assert '\ufeffColumn1' not in cleaned_df.columns
        assert len(log['bom_removed']) == 1
    
    def test_whitespace_stripping(self):
        """Test whitespace stripping from column names"""
        df = pd.DataFrame({' Column1 ': [1, 2], '  Column2': [3, 4]})
        cleaned_df, log = clean_columns(df)
        
        assert 'Column1' in cleaned_df.columns
        assert 'Column2' in cleaned_df.columns
        assert len(log['whitespace_stripped']) == 2
    
    def test_duplicate_columns_keep_first(self):
        """Test that duplicate columns keep only first occurrence"""
        df = pd.DataFrame([[1, 2, 3]], columns=['A', 'B', 'A'])
        cleaned_df, log = clean_columns(df)
        
        assert len(cleaned_df.columns) == 2
        assert cleaned_df.iloc[0]['A'] == 1  # First occurrence kept
        assert len(log['duplicates_dropped']) == 1


class TestBuildBalanceBounds:
    """Tests for build_balance_bounds function"""
    
    def test_min_gt_max_swap(self):
        """Test: If Min=10, Max=5 => lower=5, upper=10, flag=1"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [10, 5, 8],
            'Max_CurrentAccount_Balance': [5, 10, 8],
        })
        
        result = build_balance_bounds(df, 'CurrentAccount')
        
        # Row 0: Min=10, Max=5 => lower=5, upper=10, flag=1
        assert result.loc[0, 'lower_CurrentAccount'] == 5
        assert result.loc[0, 'upper_CurrentAccount'] == 10
        assert result.loc[0, 'flag_CurrentAccount_min_gt_max'] == 1
        
        # Row 1: Min=5, Max=10 => lower=5, upper=10, flag=0
        assert result.loc[1, 'lower_CurrentAccount'] == 5
        assert result.loc[1, 'upper_CurrentAccount'] == 10
        assert result.loc[1, 'flag_CurrentAccount_min_gt_max'] == 0
        
        # Row 2: Min=8, Max=8 => lower=8, upper=8, flag=0
        assert result.loc[2, 'lower_CurrentAccount'] == 8
        assert result.loc[2, 'upper_CurrentAccount'] == 8
        assert result.loc[2, 'flag_CurrentAccount_min_gt_max'] == 0
    
    def test_original_columns_preserved(self):
        """Test that original Min/Max columns are NOT overwritten"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [10, 5],
            'Max_CurrentAccount_Balance': [5, 10],
        })
        
        result = build_balance_bounds(df, 'CurrentAccount')
        
        # Original columns should be unchanged
        assert result.loc[0, 'Min_CurrentAccount_Balance'] == 10
        assert result.loc[0, 'Max_CurrentAccount_Balance'] == 5
    
    def test_negative_values(self):
        """Test bounds work correctly with negative values"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [-100, -50],
            'Max_CurrentAccount_Balance': [-200, 100],
        })
        
        result = build_balance_bounds(df, 'CurrentAccount')
        
        # Row 0: Min=-100, Max=-200 => lower=-200, upper=-100
        assert result.loc[0, 'lower_CurrentAccount'] == -200
        assert result.loc[0, 'upper_CurrentAccount'] == -100
        assert result.loc[0, 'flag_CurrentAccount_min_gt_max'] == 1
        
        # Row 1: Min=-50, Max=100 => lower=-50, upper=100
        assert result.loc[1, 'lower_CurrentAccount'] == -50
        assert result.loc[1, 'upper_CurrentAccount'] == 100


class TestAvgOutsideBounds:
    """Tests for avg_outside_bounds function"""
    
    def test_avg_outside_flagged(self):
        """Test: Avg outside [lower, upper] => flag=1 and Avg2 clipped"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [0, 0],
            'Max_CurrentAccount_Balance': [100, 100],
            'Avg_CurrentAccount_Balance': [150, 50],  # 150 outside, 50 inside
        })
        
        # First compute bounds
        df = build_balance_bounds(df, 'CurrentAccount')
        result = avg_outside_bounds(df, 'CurrentAccount')
        
        # Row 0: Avg=150 > upper=100 => flag=1, Avg2=100
        assert result.loc[0, 'flag_CurrentAccount_avg_outside'] == 1
        assert result.loc[0, 'Avg2_CurrentAccount'] == 100
        
        # Row 1: Avg=50 in [0, 100] => flag=0, Avg2=50
        assert result.loc[1, 'flag_CurrentAccount_avg_outside'] == 0
        assert result.loc[1, 'Avg2_CurrentAccount'] == 50
    
    def test_avg_below_lower(self):
        """Test: Avg < lower => flag=1 and Avg2 clipped to lower"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [50],
            'Max_CurrentAccount_Balance': [100],
            'Avg_CurrentAccount_Balance': [10],  # Below lower
        })
        
        df = build_balance_bounds(df, 'CurrentAccount')
        result = avg_outside_bounds(df, 'CurrentAccount')
        
        assert result.loc[0, 'flag_CurrentAccount_avg_outside'] == 1
        assert result.loc[0, 'Avg2_CurrentAccount'] == 50  # Clipped to lower
    
    def test_avg_with_swapped_minmax(self):
        """Test: Avg checked against DERIVED bounds, not raw Min/Max"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [100],  # Actually max
            'Max_CurrentAccount_Balance': [0],    # Actually min
            'Avg_CurrentAccount_Balance': [50],   # Inside [0, 100]
        })
        
        df = build_balance_bounds(df, 'CurrentAccount')
        result = avg_outside_bounds(df, 'CurrentAccount')
        
        # After derivation: lower=0, upper=100
        # Avg=50 is inside [0, 100] => flag=0
        assert result.loc[0, 'flag_CurrentAccount_avg_outside'] == 0
        assert result.loc[0, 'Avg2_CurrentAccount'] == 50
    
    def test_currentaccount_mild_outside(self):
        """Test: CurrentAccount mild outside (r2 <= 2, r1 in [0,2]) => clipped"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [0],
            'Max_CurrentAccount_Balance': [100],
            'Avg_CurrentAccount_Balance': [150],  # r2 = (150-0)/(100-0) = 1.5, r1 = 150/100 = 1.5
        })
        
        df = build_balance_bounds(df, 'CurrentAccount')
        result = avg_outside_bounds(df, 'CurrentAccount')
        
        # This should be MILD (r2 = 1.5 <= 2, r1 = 1.5 in [0, 2])
        assert result.loc[0, 'flag_CurrentAccount_avg_outside_mild'] == 1
        assert result.loc[0, 'flag_CurrentAccount_avg_outside_extreme'] == 0
        # Mild cases get clipped
        assert result.loc[0, 'Avg2_CurrentAccount'] == 100
    
    def test_currentaccount_extreme_outside(self):
        """Test: CurrentAccount extreme outside (r1 >> 2 or r2 >> 2) => NOT clipped"""
        df = pd.DataFrame({
            'Min_CurrentAccount_Balance': [100],
            'Max_CurrentAccount_Balance': [200],
            'Avg_CurrentAccount_Balance': [2000],  # r1 = 2000/200 = 10, r2 = (2000-100)/(200-100) = 19
        })
        
        df = build_balance_bounds(df, 'CurrentAccount')
        result = avg_outside_bounds(df, 'CurrentAccount')
        
        # This should be EXTREME (r1 = 10 > 2, r2 = 19 > 2)
        assert result.loc[0, 'flag_CurrentAccount_avg_outside_mild'] == 0
        assert result.loc[0, 'flag_CurrentAccount_avg_outside_extreme'] == 1
        # Extreme cases keep original (NO clipping)
        assert result.loc[0, 'Avg2_CurrentAccount'] == 2000
    
    def test_termloan_always_clips(self):
        """Test: TermDeposit and Loan always clip (no mild/extreme split)"""
        df = pd.DataFrame({
            'Min_TermDeposit_Balance': [100],
            'Max_TermDeposit_Balance': [200],
            'Avg_TermDeposit_Balance': [500],  # Way outside
        })
        
        df = build_balance_bounds(df, 'TermDeposit')
        result = avg_outside_bounds(df, 'TermDeposit')
        
        # TermDeposit should always clip
        assert result.loc[0, 'flag_TermDeposit_avg_outside'] == 1
        assert result.loc[0, 'Avg2_TermDeposit'] == 200  # Clipped to upper


class TestTenureRules:
    """Tests for tenure_rules function"""
    
    def test_tenure_gt_age_hard_flag(self):
        """Test: Tenure > Age => flag_tenure_gt_age = 1 (HARD)"""
        df = pd.DataFrame({
            'Age': [30, 30, 30],
            'Tenure': [35, 30, 25],  # 35 > 30, 30 = 30, 25 < 30
        })
        
        # Force years mode for predictable behavior
        result = tenure_rules(df, unit='years')
        
        # Row 0: Tenure=35 > Age=30 => HARD flag
        assert result.loc[0, 'flag_tenure_gt_age'] == 1
        
        # Row 1: Tenure=30 = Age=30 => No HARD flag (within tolerance)
        assert result.loc[1, 'flag_tenure_gt_age'] == 0
        
        # Row 2: Tenure=25 < Age=30 => No HARD flag
        assert result.loc[2, 'flag_tenure_gt_age'] == 0
    
    def test_start_age_lt18_soft_flag(self):
        """Test: start_age < 18 => flag_start_age_lt18 = 1 (SOFT only)"""
        df = pd.DataFrame({
            'Age': [30, 30, 25],
            'Tenure': [15, 10, 10],
        })
        
        # Force years mode for predictable behavior
        result = tenure_rules(df, unit='years')
        
        # Row 0: start_age = 30 - 15 = 15 < 18 => SOFT flag
        assert result.loc[0, 'start_age'] == 15
        assert result.loc[0, 'flag_start_age_lt18'] == 1
        assert result.loc[0, 'flag_tenure_gt_age'] == 0  # NOT a hard error
        
        # Row 1: start_age = 30 - 10 = 20 >= 18 => No SOFT flag
        assert result.loc[1, 'start_age'] == 20
        assert result.loc[1, 'flag_start_age_lt18'] == 0
        
        # Row 2: start_age = 25 - 10 = 15 < 18 => SOFT flag
        assert result.loc[2, 'start_age'] == 15
        assert result.loc[2, 'flag_start_age_lt18'] == 1
    
    def test_tenure_in_months(self):
        """Test: Tenure in months, Age=18, Tenure=40 months => Tenure_years=3.33, start_age_years~14.67"""
        df = pd.DataFrame({
            'Age': [18, 25, 30],
            'Tenure': [40, 60, 120],  # In months: 3.33, 5, 10 years
        })
        
        # Force months mode
        result = tenure_rules(df, unit='months')
        
        # Check Tenure_years
        assert np.isclose(result.loc[0, 'Tenure_years'], 40 / 12, rtol=1e-5)
        assert np.isclose(result.loc[1, 'Tenure_years'], 60 / 12, rtol=1e-5)
        assert np.isclose(result.loc[2, 'Tenure_years'], 120 / 12, rtol=1e-5)
        
        # Row 0: Age=18, Tenure_years=3.33 => start_age_years = 18 - 3.33 = 14.67
        assert np.isclose(result.loc[0, 'start_age_years'], 18 - 40/12, rtol=1e-5)
        
        # Tenure_years=3.33 < Age=18 => tenure_gt_age should be 0
        assert result.loc[0, 'flag_tenure_gt_age'] == 0
        
        # start_age_years = 14.67 < 18 => flag_start_age_lt18 = 1
        assert result.loc[0, 'flag_start_age_lt18'] == 1
        
        # Check flag for assumed months
        assert result.loc[0, 'flag_tenure_unit_assumed_months'] == 1
    
    def test_tenure_auto_detect_months(self):
        """Test auto-detection of tenure unit as months"""
        # Create data where years interpretation gives many start_age < 0
        # but months interpretation gives all start_age >= 0
        df = pd.DataFrame({
            'Age': [30, 25, 35, 40, 28],
            'Tenure': [360, 300, 420, 480, 336],  # In months: 30, 25, 35, 40, 28 years
        })
        
        # If interpreted as years: start_age = Age - Tenure < 0 for all
        # If interpreted as months: start_age = Age - Tenure/12 = 0 for all
        
        detected = detect_tenure_unit(df)
        assert detected == 'months', f"Expected 'months', got '{detected}'"
    
    def test_tenure_auto_detect_years(self):
        """Test auto-detection of tenure unit as years"""
        # Create data where years interpretation is fine
        df = pd.DataFrame({
            'Age': [30, 25, 35, 40, 28],
            'Tenure': [5, 3, 10, 15, 8],  # In years, all start_age > 18
        })
        
        detected = detect_tenure_unit(df)
        assert detected == 'years', f"Expected 'years', got '{detected}'"


class TestTermDepositNegativeRules:
    """Tests for termdeposit_negative_rules function"""
    
    def test_negative_flagged_suspicious(self):
        """Test: Any negative TermDeposit => suspicious flag set"""
        df = pd.DataFrame({
            'Min_TermDeposit_Balance': [-100, 100, 50],
            'Avg_TermDeposit_Balance': [50, -50, 75],
            'Max_TermDeposit_Balance': [200, 200, -10],
        })
        
        result = termdeposit_negative_rules(df)
        
        # Row 0: Min < 0 => flag
        assert result.loc[0, 'flag_termdeposit_negative_any'] == 1
        
        # Row 1: Avg < 0 => flag
        assert result.loc[1, 'flag_termdeposit_negative_any'] == 1
        
        # Row 2: Max < 0 => flag
        assert result.loc[2, 'flag_termdeposit_negative_any'] == 1
    
    def test_positive_no_flag(self):
        """Test: All positive TermDeposit => no flag"""
        df = pd.DataFrame({
            'Min_TermDeposit_Balance': [100],
            'Avg_TermDeposit_Balance': [200],
            'Max_TermDeposit_Balance': [300],
        })
        
        result = termdeposit_negative_rules(df)
        
        assert result.loc[0, 'flag_termdeposit_negative_any'] == 0
    
    def test_slog_computed_without_nan(self):
        """Test: signed_log features computed correctly, no NaNs"""
        df = pd.DataFrame({
            'Min_TermDeposit_Balance': [-1000, 0, 1000],
            'Avg_TermDeposit_Balance': [-500, 0, 500],
            'Max_TermDeposit_Balance': [-100, 0, 100],
        })
        
        result = termdeposit_negative_rules(df)
        
        # Check slog columns exist
        slog_cols = [c for c in result.columns if c.startswith('slog_')]
        assert len(slog_cols) == 3
        
        # Check no NaNs
        for col in slog_cols:
            assert result[col].isna().sum() == 0
        
        # Check signed_log formula: sign(x) * log1p(|x|)
        # For x = -1000: sign = -1, log1p(1000) ≈ 6.908
        expected = -1 * np.log1p(1000)
        assert np.isclose(result.loc[0, 'slog_MinTermDeposit'], expected, rtol=1e-5)
        
        # For x = 1000: sign = 1, log1p(1000) ≈ 6.908
        expected = 1 * np.log1p(1000)
        assert np.isclose(result.loc[2, 'slog_MinTermDeposit'], expected, rtol=1e-5)
        
        # For x = 0: sign = 0, log1p(0) = 0 => 0
        assert result.loc[1, 'slog_MinTermDeposit'] == 0


class TestApplyAllRules:
    """Integration tests for apply_all_rules function"""
    
    def test_full_pipeline(self):
        """Test full pipeline with all rule types"""
        # Note: With auto-detection, Tenure values are interpreted correctly.
        # We use Tenure values that clearly indicate years vs months based on context.
        df = pd.DataFrame({
            'Customer_number': [1, 2, 3],
            'Age': [30, 25, 40],
            'Tenure': [15, 10, 500],  # Row 2: Tenure=500 months = 41.67 years > Age=40
            'Min_CurrentAccount_Balance': [100, 50, 0],
            'Avg_CurrentAccount_Balance': [150, 75, 50],
            'Max_CurrentAccount_Balance': [50, 100, 100],  # Row 0: Min > Max
            'Min_TermDeposit_Balance': [-100, 200, 300],  # Row 0: negative
            'Avg_TermDeposit_Balance': [50, 250, 350],
            'Max_TermDeposit_Balance': [100, 300, 400],
            'Min_Loan_Balance': [0, 0, 0],
            'Avg_Loan_Balance': [100, 100, 100],
            'Max_Loan_Balance': [200, 200, 200],
        })
        
        result, report = apply_all_rules(df)
        
        # Check flags exist
        assert 'flag_CurrentAccount_min_gt_max' in result.columns
        assert 'flag_CurrentAccount_avg_outside' in result.columns
        assert 'flag_tenure_gt_age' in result.columns
        assert 'flag_start_age_lt18' in result.columns
        assert 'flag_termdeposit_negative_any' in result.columns
        
        # Check specific flags
        assert result.loc[0, 'flag_CurrentAccount_min_gt_max'] == 1  # Min=100 > Max=50
        # Row 2: Tenure=500 months => Tenure_years=41.67 > Age=40 => HARD flag
        assert result.loc[2, 'flag_tenure_gt_age'] == 1
        assert result.loc[0, 'flag_termdeposit_negative_any'] == 1  # Min=-100
        
        # Check derived bounds
        assert result.loc[0, 'lower_CurrentAccount'] == 50
        assert result.loc[0, 'upper_CurrentAccount'] == 100
        
        # Check report structure
        assert 'counts' in report
        assert 'overlaps' in report
        assert 'summary' in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
