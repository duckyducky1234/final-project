"""
Data Contracts & Validation Module
====================================
Uses pandera to validate train.csv against defined schema and business rules.
Outputs: violations_summary.md, bad_rows.csv, feature_health.csv

NO DATA MODIFICATION - AUDIT ONLY
"""

import pandas as pd
import numpy as np
import pandera as pa
from pandera import Column, Check, DataFrameSchema
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ValidationConfig:
    """Validation configuration"""
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports/validation")
    
    # Column definitions
    id_col: str = "Customer_number"
    target_col: str = "Avg_Trans_Amount"
    
    # Binary columns (must be in {0, 1})
    binary_cols: List[str] = field(default_factory=lambda: [
        'Client_gender', 'Staff', 'SMS', 'Churn'
    ])
    
    # Count columns (must be >= 0, integer-like)
    count_cols: List[str] = field(default_factory=lambda: [
        'No_CurrentAccount', 'No_TermDeposit', 'No_Loan', 
        'No_CC', 'No_DC', 'Type_Transactions', 'No_Activity_Name'
    ])
    
    # Categorical columns
    categorical_cols: List[str] = field(default_factory=lambda: [
        'Verify_method', 'EB_register_channel'
    ])
    
    # Balance groups: (min_col, avg_col, max_col)
    balance_groups: Dict = field(default_factory=lambda: {
        'CurrentAccount': (
            'Min_CurrentAccount_Balance', 
            'Avg_CurrentAccount_Balance', 
            'Max_CurrentAccount_Balance'
        ),
        'TermDeposit': (
            'Min_TermDeposit_Balance', 
            'Avg_TermDeposit_Balance', 
            'Max_TermDeposit_Balance'
        ),
        'Loan': (
            'Min_Loan_Balance', 
            'Avg_Loan_Balance', 
            'Max_Loan_Balance'
        ),
    })
    
    # Age constraints
    age_min: int = 18
    age_max: int = 120
    
    # Target constraints
    target_min: float = 0


CFG = ValidationConfig()


# =============================================================================
# CUSTOM CHECKS
# =============================================================================

def check_min_le_max(df: pd.DataFrame, min_col: str, max_col: str) -> pd.Series:
    """Check Min <= Max for balance columns"""
    return df[min_col] <= df[max_col]


def check_avg_in_range(df: pd.DataFrame, min_col: str, avg_col: str, max_col: str) -> pd.Series:
    """Check Min <= Avg <= Max for balance columns"""
    return (df[avg_col] >= df[min_col]) & (df[avg_col] <= df[max_col])


def check_tenure_vs_age(df: pd.DataFrame) -> pd.Series:
    """Check Tenure <= Age - 18"""
    return df['Tenure'] <= (df['Age'] - 18)


def check_zero_count_balance(df: pd.DataFrame, count_col: str, balance_cols: List[str]) -> pd.Series:
    """If count == 0, balances should be 0 or NaN (not positive)"""
    zero_count = df[count_col] == 0
    # For rows with zero count, check if any balance is non-zero (excluding NaN)
    violations = pd.Series(False, index=df.index)
    for col in balance_cols:
        has_nonzero = zero_count & (df[col].notna()) & (df[col] != 0)
        violations = violations | has_nonzero
    return ~violations  # Return True for valid rows


# =============================================================================
# VALIDATION RULES
# =============================================================================

class DataValidator:
    """Comprehensive data validation using pandera"""
    
    def __init__(self, cfg: ValidationConfig = CFG):
        self.cfg = cfg
        self.violations: Dict[str, pd.DataFrame] = {}
        self.feature_health: List[Dict] = []
        
    def _build_base_schema(self) -> DataFrameSchema:
        """Build pandera schema for basic column validations"""
        columns = {
            # ID column
            self.cfg.id_col: Column(
                pa.Int64, 
                nullable=False,
                unique=True,
                coerce=True,
                checks=[Check.gt(0, name="positive_id")]
            ),
            
            # Age
            "Age": Column(
                pa.Float64,
                nullable=True,
                coerce=True,
                checks=[
                    Check.ge(0, name="age_non_negative"),
                ]
            ),
            
            # Tenure
            "Tenure": Column(
                pa.Float64,
                nullable=True,
                coerce=True,
                checks=[
                    Check.ge(0, name="tenure_non_negative"),
                ]
            ),
            
            # Avg_Trans_no_month
            "Avg_Trans_no_month": Column(
                pa.Float64,
                nullable=True,
                coerce=True,
                checks=[
                    Check.ge(0, name="trans_no_non_negative"),
                ]
            ),
        }
        
        # Binary columns
        for col in self.cfg.binary_cols:
            columns[col] = Column(
                pa.Float64,  # Could have NaN
                nullable=True,
                coerce=True,
                checks=[
                    Check.isin([0, 1, 0.0, 1.0], ignore_na=True, name=f"{col}_binary"),
                ]
            )
        
        # Count columns
        for col in self.cfg.count_cols:
            columns[col] = Column(
                pa.Float64,
                nullable=True,
                coerce=True,
                checks=[
                    Check.ge(0, ignore_na=True, name=f"{col}_non_negative"),
                ]
            )
        
        # Categorical columns
        for col in self.cfg.categorical_cols:
            columns[col] = Column(
                pa.Float64,
                nullable=True,
                coerce=True,
                checks=[
                    Check.isin([0, 1, 2, 0.0, 1.0, 2.0], ignore_na=True, name=f"{col}_valid_category"),
                ]
            )
        
        # Balance columns (just type check, range checks done separately)
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            for col in [min_col, avg_col, max_col]:
                columns[col] = Column(
                    pa.Float64,
                    nullable=True,
                    coerce=True,
                )
        
        # Target column
        columns[self.cfg.target_col] = Column(
            pa.Float64,
            nullable=True,
            coerce=True,
            checks=[
                Check.ge(0, ignore_na=True, name="target_non_negative"),
            ]
        )
        
        return DataFrameSchema(columns, coerce=True, strict=False)
    
    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[Dict]]:
        """Run pandera schema validation"""
        schema = self._build_base_schema()
        errors = []
        
        try:
            schema.validate(df, lazy=True)
            return True, errors
        except pa.errors.SchemaErrors as e:
            for error in e.failure_cases.itertuples():
                errors.append({
                    'check': error.check,
                    'column': error.column,
                    'failure_case': error.failure_case,
                    'index': error.index,
                })
            return False, errors
    
    def validate_balance_rules(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Validate Min <= Avg <= Max for all balance groups"""
        violations = {}
        
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            # Rule 1: Min <= Max
            min_max_violation = df[min_col] > df[max_col]
            if min_max_violation.any():
                violations[f'{group}_min_gt_max'] = df[min_max_violation][[
                    self.cfg.id_col, min_col, avg_col, max_col
                ]].copy()
            
            # Rule 2: Avg in [Min, Max]
            avg_outside = (df[avg_col] < df[min_col]) | (df[avg_col] > df[max_col])
            if avg_outside.any():
                violations[f'{group}_avg_outside_range'] = df[avg_outside][[
                    self.cfg.id_col, min_col, avg_col, max_col
                ]].copy()
        
        return violations
    
    def validate_age_rules(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Validate age-related rules"""
        violations = {}
        
        # Age < 18
        underage = df['Age'] < self.cfg.age_min
        if underage.any():
            violations['age_under_18'] = df[underage][[
                self.cfg.id_col, 'Age'
            ]].copy()
        
        # Age > 120 (unreasonable)
        overage = df['Age'] > self.cfg.age_max
        if overage.any():
            violations['age_over_120'] = df[overage][[
                self.cfg.id_col, 'Age'
            ]].copy()
        
        # Tenure > Age - 18
        tenure_violation = df['Tenure'] > (df['Age'] - 18)
        if tenure_violation.any():
            violations['tenure_exceeds_adult_age'] = df[tenure_violation][[
                self.cfg.id_col, 'Age', 'Tenure'
            ]].copy()
        
        # Tenure < 0
        tenure_negative = df['Tenure'] < 0
        if tenure_negative.any():
            violations['tenure_negative'] = df[tenure_negative][[
                self.cfg.id_col, 'Tenure'
            ]].copy()
        
        return violations
    
    def validate_negative_values(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Check for suspicious negative values"""
        violations = {}
        
        # TermDeposit should not be negative (savings account)
        td_cols = ['Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance']
        for col in td_cols:
            negative = df[col] < 0
            if negative.any():
                violations[f'{col}_negative'] = df[negative][[
                    self.cfg.id_col, col
                ]].copy()
        
        return violations
    
    def validate_zero_count_consistency(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """If No_X == 0, balances should ideally be 0 or NaN"""
        violations = {}
        
        group_count_map = {
            'CurrentAccount': 'No_CurrentAccount',
            'TermDeposit': 'No_TermDeposit',
            'Loan': 'No_Loan',
        }
        
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            count_col = group_count_map[group]
            balance_cols = [min_col, avg_col, max_col]
            
            zero_count = df[count_col] == 0
            
            for col in balance_cols:
                # Has non-zero balance when count is 0
                has_nonzero = zero_count & df[col].notna() & (df[col] != 0)
                if has_nonzero.any():
                    violations[f'{col}_nonzero_when_count_zero'] = df[has_nonzero][[
                        self.cfg.id_col, count_col, col
                    ]].copy()
        
        return violations
    
    def compute_feature_health(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute health metrics for each feature"""
        health = []
        
        for col in df.columns:
            if col == self.cfg.id_col:
                continue
                
            series = df[col]
            
            stats = {
                'column': col,
                'dtype': str(series.dtype),
                'missing_count': series.isna().sum(),
                'missing_pct': series.isna().mean() * 100,
                'unique_count': series.nunique(),
                'unique_pct': series.nunique() / len(df) * 100,
            }
            
            if pd.api.types.is_numeric_dtype(series):
                stats.update({
                    'min': series.min(),
                    'max': series.max(),
                    'mean': series.mean(),
                    'std': series.std(),
                    'median': series.median(),
                    'zeros_count': (series == 0).sum(),
                    'zeros_pct': (series == 0).mean() * 100,
                    'negative_count': (series < 0).sum(),
                    'negative_pct': (series < 0).mean() * 100,
                })
            else:
                stats.update({
                    'min': None,
                    'max': None,
                    'mean': None,
                    'std': None,
                    'median': None,
                    'zeros_count': None,
                    'zeros_pct': None,
                    'negative_count': None,
                    'negative_pct': None,
                })
            
            health.append(stats)
        
        return pd.DataFrame(health)
    
    def validate(self, df: pd.DataFrame) -> Dict:
        """Run all validations"""
        print("=" * 70)
        print("DATA VALIDATION REPORT")
        print("=" * 70)
        print(f"\nDataset: {len(df)} rows × {len(df.columns)} columns")
        
        all_violations = {}
        all_bad_rows = set()
        
        # 1. Schema validation
        print("\n[1/5] Schema Validation...")
        is_valid, schema_errors = self.validate_schema(df)
        if schema_errors:
            print(f"      ❌ {len(schema_errors)} schema errors found")
            for err in schema_errors[:5]:
                print(f"         - {err['column']}: {err['check']}")
            all_violations['schema_errors'] = pd.DataFrame(schema_errors)
        else:
            print("      ✅ Schema valid")
        
        # 2. Balance rules
        print("\n[2/5] Balance Rules (Min ≤ Avg ≤ Max)...")
        balance_violations = self.validate_balance_rules(df)
        for rule, violations_df in balance_violations.items():
            count = len(violations_df)
            pct = count / len(df) * 100
            print(f"      ❌ {rule}: {count} rows ({pct:.2f}%)")
            all_violations[rule] = violations_df
            all_bad_rows.update(violations_df[self.cfg.id_col].tolist())
        if not balance_violations:
            print("      ✅ All balance rules satisfied")
        
        # 3. Age rules
        print("\n[3/5] Age/Tenure Rules...")
        age_violations = self.validate_age_rules(df)
        for rule, violations_df in age_violations.items():
            count = len(violations_df)
            pct = count / len(df) * 100
            print(f"      ❌ {rule}: {count} rows ({pct:.2f}%)")
            all_violations[rule] = violations_df
            all_bad_rows.update(violations_df[self.cfg.id_col].tolist())
        if not age_violations:
            print("      ✅ All age rules satisfied")
        
        # 4. Negative values
        print("\n[4/5] Negative Value Audit...")
        negative_violations = self.validate_negative_values(df)
        for rule, violations_df in negative_violations.items():
            count = len(violations_df)
            pct = count / len(df) * 100
            print(f"      ⚠️  {rule}: {count} rows ({pct:.2f}%)")
            all_violations[rule] = violations_df
        if not negative_violations:
            print("      ✅ No suspicious negatives")
        
        # 5. Zero count consistency
        print("\n[5/5] Zero-Count Consistency...")
        zero_violations = self.validate_zero_count_consistency(df)
        for rule, violations_df in zero_violations.items():
            count = len(violations_df)
            pct = count / len(df) * 100
            print(f"      ⚠️  {rule}: {count} rows ({pct:.2f}%)")
            all_violations[rule] = violations_df
        if not zero_violations:
            print("      ✅ Zero-count consistency OK")
        
        # Feature health
        print("\n[+] Computing Feature Health...")
        feature_health = self.compute_feature_health(df)
        
        # Summary
        total_violations = sum(len(v) for v in all_violations.values())
        unique_bad_rows = len(all_bad_rows)
        
        print("\n" + "=" * 70)
        print("VALIDATION SUMMARY")
        print("=" * 70)
        print(f"  Total violation instances: {total_violations}")
        print(f"  Unique rows with violations: {unique_bad_rows} ({unique_bad_rows/len(df)*100:.2f}%)")
        print(f"  Violation types: {len(all_violations)}")
        
        return {
            'violations': all_violations,
            'bad_row_ids': list(all_bad_rows),
            'feature_health': feature_health,
            'summary': {
                'total_rows': len(df),
                'total_violations': total_violations,
                'unique_bad_rows': unique_bad_rows,
                'violation_types': len(all_violations),
            }
        }
    
    def export_reports(
        self, 
        df: pd.DataFrame,
        validation_result: Dict, 
        output_dir: Path = None
    ):
        """Export validation reports"""
        if output_dir is None:
            output_dir = self.cfg.reports_dir
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        violations = validation_result['violations']
        bad_row_ids = validation_result['bad_row_ids']
        feature_health = validation_result['feature_health']
        summary = validation_result['summary']
        
        # 1. violations_summary.md
        with open(output_dir / "violations_summary.md", 'w', encoding='utf-8') as f:
            f.write("# Data Validation Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Dataset:** train.csv\n\n")
            
            f.write("## Summary\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            f.write(f"| Total Rows | {summary['total_rows']:,} |\n")
            f.write(f"| Total Violations | {summary['total_violations']:,} |\n")
            f.write(f"| Unique Bad Rows | {summary['unique_bad_rows']:,} |\n")
            f.write(f"| Bad Row % | {summary['unique_bad_rows']/summary['total_rows']*100:.2f}% |\n")
            f.write(f"| Violation Types | {summary['violation_types']} |\n\n")
            
            f.write("## Violations by Rule\n\n")
            f.write("| Rule | Count | % |\n")
            f.write("|------|-------|---|\n")
            for rule, violations_df in sorted(violations.items(), key=lambda x: -len(x[1])):
                count = len(violations_df)
                pct = count / summary['total_rows'] * 100
                f.write(f"| {rule} | {count:,} | {pct:.2f}% |\n")
            
            f.write("\n## Violation Details\n\n")
            for rule, violations_df in violations.items():
                f.write(f"### {rule}\n\n")
                f.write(f"**Count:** {len(violations_df)}\n\n")
                if len(violations_df) > 0:
                    sample = violations_df.head(5)
                    f.write("**Sample (first 5 rows):**\n\n")
                    f.write(sample.to_markdown(index=False))
                    f.write("\n\n")
            
            f.write("## Feature Health Summary\n\n")
            f.write("See `feature_health.csv` for complete statistics.\n\n")
            
            # High-risk features
            f.write("### Features with Issues\n\n")
            issues = feature_health[
                (feature_health['missing_pct'] > 0) | 
                (feature_health['negative_pct'].fillna(0) > 0)
            ][['column', 'missing_pct', 'negative_pct']].copy()
            if len(issues) > 0:
                f.write(issues.to_markdown(index=False))
            else:
                f.write("No significant issues found.\n")
        
        # 2. bad_rows.csv
        if bad_row_ids:
            bad_rows = df[df[self.cfg.id_col].isin(bad_row_ids)].copy()
            bad_rows.to_csv(output_dir / "bad_rows.csv", index=False)
        else:
            pd.DataFrame().to_csv(output_dir / "bad_rows.csv", index=False)
        
        # 3. feature_health.csv
        feature_health.to_csv(output_dir / "feature_health.csv", index=False)
        
        # 4. Individual violation CSVs
        violations_dir = output_dir / "violations"
        violations_dir.mkdir(exist_ok=True)
        for rule, violations_df in violations.items():
            violations_df.to_csv(violations_dir / f"{rule}.csv", index=False)
        
        print(f"\n📁 Reports saved to: {output_dir}")
        print(f"   - violations_summary.md")
        print(f"   - bad_rows.csv ({len(bad_row_ids)} rows)")
        print(f"   - feature_health.csv ({len(feature_health)} features)")
        print(f"   - violations/*.csv ({len(violations)} files)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run validation on train.csv"""
    cfg = ValidationConfig()
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(cfg.data_dir / "train.csv")
    
    # Validate
    validator = DataValidator(cfg)
    result = validator.validate(df)
    
    # Export reports
    validator.export_reports(df, result)
    
    return result


if __name__ == "__main__":
    result = main()
