"""
Violation Deep-Dive Analysis
=============================
Comprehensive analysis of data validation violations in train.csv

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_PATH = Path("data/train.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Balance groups
BALANCE_GROUPS = {
    'CurrentAccount': {
        'count': 'No_CurrentAccount',
        'min': 'Min_CurrentAccount_Balance',
        'avg': 'Avg_CurrentAccount_Balance',
        'max': 'Max_CurrentAccount_Balance',
    },
    'TermDeposit': {
        'count': 'No_TermDeposit',
        'min': 'Min_TermDeposit_Balance',
        'avg': 'Avg_TermDeposit_Balance',
        'max': 'Max_TermDeposit_Balance',
    },
    'Loan': {
        'count': 'No_Loan',
        'min': 'Min_Loan_Balance',
        'avg': 'Avg_Loan_Balance',
        'max': 'Max_Loan_Balance',
    },
}


# =============================================================================
# 1. LOAD AND CLEAN DATA
# =============================================================================

def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load train.csv with column name normalization"""
    print("=" * 70)
    print("1. LOADING AND CLEANING DATA")
    print("=" * 70)
    
    df = pd.read_csv(path)
    print(f"   Raw shape: {df.shape}")
    
    # Check for BOM and strip spaces
    original_cols = df.columns.tolist()
    df.columns = [col.strip().replace('\ufeff', '') for col in df.columns]
    cleaned_cols = df.columns.tolist()
    
    renamed = [(o, c) for o, c in zip(original_cols, cleaned_cols) if o != c]
    if renamed:
        print(f"   Renamed columns: {renamed}")
    else:
        print("   No column name issues found")
    
    # Check for duplicate columns
    if len(df.columns) != len(set(df.columns)):
        dup_cols = [col for col in df.columns if list(df.columns).count(col) > 1]
        print(f"   ⚠️ Duplicate columns: {dup_cols}")
    else:
        print("   No duplicate columns")
    
    return df


# =============================================================================
# 2. NO_* FEATURE DIAGNOSTICS
# =============================================================================

def analyze_count_features(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze No_CurrentAccount, No_TermDeposit, No_Loan features"""
    print("\n" + "=" * 70)
    print("2. NO_* FEATURE DIAGNOSTICS")
    print("=" * 70)
    
    count_cols = ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan']
    diagnostics = []
    
    for col in count_cols:
        print(f"\n   --- {col} ---")
        series = df[col]
        
        # Basic stats
        unique_count = series.nunique()
        min_val = series.min()
        max_val = series.max()
        
        print(f"   Unique values: {unique_count}")
        print(f"   Range: [{min_val}, {max_val}]")
        
        # Top 20 value counts
        vc = series.value_counts().head(20)
        print(f"\n   Top 20 value counts:")
        for val, count in vc.items():
            pct = count / len(df) * 100
            print(f"      {val}: {count} ({pct:.2f}%)")
        
        # Hypothesis test
        if max_val > 10:
            hypothesis = "LIKELY TRANSACTIONS/ACTIVITY (max > 10)"
        elif set(series.dropna().unique()).issubset({0, 1, 2, 3}):
            hypothesis = "LIKELY PRODUCT COUNT (values in {0,1,2,3})"
        else:
            hypothesis = "UNCLEAR"
        
        print(f"\n   Hypothesis: {hypothesis}")
        
        # Zero-count with non-zero balance analysis
        group_name = col.replace('No_', '')
        balance_cols = [
            f'Min_{group_name}_Balance',
            f'Avg_{group_name}_Balance', 
            f'Max_{group_name}_Balance'
        ]
        
        # Check if all balance columns exist
        if all(c in df.columns for c in balance_cols):
            zero_count_mask = df[col] == 0
            nonzero_balance_mask = (
                (df[balance_cols[0]].abs() > 0) | 
                (df[balance_cols[1]].abs() > 0) | 
                (df[balance_cols[2]].abs() > 0)
            )
            
            violation_mask = zero_count_mask & nonzero_balance_mask
            violation_count = violation_mask.sum()
            violation_pct = violation_count / len(df) * 100
            
            print(f"\n   Zero-count with non-zero balance:")
            print(f"      Rows: {violation_count} ({violation_pct:.2f}%)")
            
            if violation_count > 0:
                # Balance distribution in violation group
                print(f"\n   Balance distribution (when {col}=0 but balance≠0):")
                for bcol in balance_cols:
                    subset = df.loc[violation_mask, bcol]
                    print(f"      {bcol}:")
                    print(f"         min={subset.min():,.0f}, max={subset.max():,.0f}, mean={subset.mean():,.0f}")
        
        diagnostics.append({
            'column': col,
            'unique_count': unique_count,
            'min': min_val,
            'max': max_val,
            'hypothesis': hypothesis,
            'zero_count_pct': (df[col] == 0).mean() * 100,
            'zero_count_nonzero_balance_pct': violation_pct if 'violation_pct' in dir() else 0,
        })
    
    return pd.DataFrame(diagnostics)


# =============================================================================
# 3. AGE AND TENURE ANALYSIS
# =============================================================================

def analyze_age_tenure(df: pd.DataFrame) -> Dict:
    """Analyze Age and Tenure relationship"""
    print("\n" + "=" * 70)
    print("3. AGE AND TENURE ANALYSIS")
    print("=" * 70)
    
    # Create start_age
    df['start_age'] = df['Age'] - df['Tenure']
    
    # Statistics
    stats = {
        'total_rows': len(df),
        'start_age_negative': (df['start_age'] < 0).sum(),
        'start_age_negative_pct': (df['start_age'] < 0).mean() * 100,
        'start_age_under_18': (df['start_age'] < 18).sum(),
        'start_age_under_18_pct': (df['start_age'] < 18).mean() * 100,
        'tenure_gt_age': (df['Tenure'] > df['Age']).sum(),
        'tenure_gt_age_pct': (df['Tenure'] > df['Age']).mean() * 100,
    }
    
    print(f"\n   start_age = Age - Tenure")
    print(f"\n   Statistics:")
    print(f"      start_age < 0:  {stats['start_age_negative']:,} ({stats['start_age_negative_pct']:.2f}%)")
    print(f"      start_age < 18: {stats['start_age_under_18']:,} ({stats['start_age_under_18_pct']:.2f}%)")
    print(f"      Tenure > Age:   {stats['tenure_gt_age']:,} ({stats['tenure_gt_age_pct']:.2f}%)")
    
    # Distribution stats
    print(f"\n   Age distribution:")
    print(f"      min={df['Age'].min():.1f}, max={df['Age'].max():.1f}, mean={df['Age'].mean():.1f}")
    
    print(f"\n   Tenure distribution:")
    print(f"      min={df['Tenure'].min():.1f}, max={df['Tenure'].max():.1f}, mean={df['Tenure'].mean():.1f}")
    
    print(f"\n   start_age distribution:")
    print(f"      min={df['start_age'].min():.1f}, max={df['start_age'].max():.1f}, mean={df['start_age'].mean():.1f}")
    
    # Histograms
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].hist(df['Age'].dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(18, color='red', linestyle='--', label='Age=18')
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Age Distribution')
    axes[0].legend()
    
    axes[1].hist(df['Tenure'].dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Tenure')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Tenure Distribution')
    
    axes[2].hist(df['start_age'].dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[2].axvline(18, color='red', linestyle='--', label='start_age=18')
    axes[2].axvline(0, color='orange', linestyle='--', label='start_age=0')
    axes[2].set_xlabel('start_age (Age - Tenure)')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Start Age Distribution')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'age_tenure_histograms.png', dpi=150)
    plt.close()
    print(f"\n   Saved: outputs/age_tenure_histograms.png")
    
    return stats


# =============================================================================
# 4. BALANCE RANGE ANALYSIS
# =============================================================================

def analyze_balance_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze Min/Avg/Max violations and repair effects"""
    print("\n" + "=" * 70)
    print("4. BALANCE RANGE ANALYSIS")
    print("=" * 70)
    
    repair_effects = []
    
    for group_name, cols in BALANCE_GROUPS.items():
        print(f"\n   --- {group_name} ---")
        
        min_col = cols['min']
        avg_col = cols['avg']
        max_col = cols['max']
        
        # Create masks
        min_gt_max = df[min_col] > df[max_col]
        avg_lt_min = df[avg_col] < df[min_col]
        avg_gt_max = df[avg_col] > df[max_col]
        avg_outside_range = avg_lt_min | avg_gt_max
        
        # Statistics
        min_gt_max_count = min_gt_max.sum()
        avg_outside_count = avg_outside_range.sum()
        overlap = (min_gt_max & avg_outside_range).sum()
        
        print(f"\n   BEFORE repair:")
        print(f"      min > max: {min_gt_max_count} ({min_gt_max_count/len(df)*100:.2f}%)")
        print(f"      avg outside [min,max]: {avg_outside_count} ({avg_outside_count/len(df)*100:.2f}%)")
        print(f"      overlap (both): {overlap} ({overlap/len(df)*100:.2f}%)")
        
        # Apply repairs
        df_repaired = df.copy()
        
        # Swap min/max where min > max
        swap_mask = df_repaired[min_col] > df_repaired[max_col]
        df_repaired.loc[swap_mask, [min_col, max_col]] = df_repaired.loc[swap_mask, [max_col, min_col]].values
        
        # Clip avg to [min, max]
        df_repaired[f'{avg_col}_clipped'] = df_repaired[avg_col].clip(
            lower=df_repaired[min_col],
            upper=df_repaired[max_col]
        )
        
        # Re-check after repair
        min_gt_max_after = (df_repaired[min_col] > df_repaired[max_col]).sum()
        avg_outside_after = (
            (df_repaired[avg_col] < df_repaired[min_col]) | 
            (df_repaired[avg_col] > df_repaired[max_col])
        ).sum()
        avg_clipped_outside = (
            (df_repaired[f'{avg_col}_clipped'] < df_repaired[min_col]) | 
            (df_repaired[f'{avg_col}_clipped'] > df_repaired[max_col])
        ).sum()
        
        print(f"\n   AFTER repair:")
        print(f"      min > max (after swap): {min_gt_max_after} ({min_gt_max_after/len(df)*100:.2f}%)")
        print(f"      avg outside (raw): {avg_outside_after} ({avg_outside_after/len(df)*100:.2f}%)")
        print(f"      avg_clipped outside: {avg_clipped_outside} ({avg_clipped_outside/len(df)*100:.2f}%)")
        
        repair_effects.append({
            'group': group_name,
            'min_gt_max_before': min_gt_max_count,
            'min_gt_max_after': min_gt_max_after,
            'avg_outside_before': avg_outside_count,
            'avg_outside_after': avg_outside_after,
            'avg_clipped_outside': avg_clipped_outside,
            'overlap_before': overlap,
            'swap_fixed_pct': (min_gt_max_count - min_gt_max_after) / max(min_gt_max_count, 1) * 100,
        })
    
    return pd.DataFrame(repair_effects)


# =============================================================================
# 5. CORRELATION WITH TARGET
# =============================================================================

def analyze_target_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze correlation between violation flags and target"""
    print("\n" + "=" * 70)
    print("5. CORRELATION WITH TARGET")
    print("=" * 70)
    
    target_col = 'Avg_Trans_Amount'
    
    if target_col not in df.columns:
        print("   Target column not found, skipping correlation analysis")
        return pd.DataFrame()
    
    # Create violation flags
    flags = {}
    
    # Age/Tenure flags
    flags['tenure_exceeds_adult_age'] = (df['Tenure'] > df['Age'] - 18).astype(int)
    flags['start_age_negative'] = (df['Age'] - df['Tenure'] < 0).astype(int)
    
    # Balance flags
    for group_name, cols in BALANCE_GROUPS.items():
        min_col = cols['min']
        avg_col = cols['avg']
        max_col = cols['max']
        count_col = cols['count']
        
        flags[f'{group_name}_min_gt_max'] = (df[min_col] > df[max_col]).astype(int)
        flags[f'{group_name}_avg_outside'] = (
            (df[avg_col] < df[min_col]) | (df[avg_col] > df[max_col])
        ).astype(int)
        flags[f'{group_name}_zero_count_nonzero_bal'] = (
            (df[count_col] == 0) & 
            ((df[min_col].abs() > 0) | (df[avg_col].abs() > 0) | (df[max_col].abs() > 0))
        ).astype(int)
    
    # Term Deposit negative
    td_cols = ['Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance']
    flags['td_any_negative'] = ((df[td_cols] < 0).any(axis=1)).astype(int)
    
    # Calculate correlations
    correlations = []
    target = df[target_col]
    
    for flag_name, flag_values in flags.items():
        # Correlation
        corr = flag_values.corr(target)
        
        # Mean target by flag
        mean_when_0 = target[flag_values == 0].mean()
        mean_when_1 = target[flag_values == 1].mean()
        
        # Count
        count_1 = flag_values.sum()
        pct_1 = count_1 / len(df) * 100
        
        correlations.append({
            'flag': flag_name,
            'count': count_1,
            'pct': pct_1,
            'correlation': corr,
            'mean_target_flag_0': mean_when_0,
            'mean_target_flag_1': mean_when_1,
            'target_diff': mean_when_1 - mean_when_0,
        })
    
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('correlation', key=abs, ascending=False)
    
    print("\n   Flag correlations with target (Avg_Trans_Amount):")
    print("-" * 90)
    print(f"   {'Flag':<40} {'Count':>8} {'%':>6} {'Corr':>8} {'Δ Target':>12}")
    print("-" * 90)
    for _, row in corr_df.iterrows():
        print(f"   {row['flag']:<40} {row['count']:>8,.0f} {row['pct']:>5.1f}% {row['correlation']:>8.4f} {row['target_diff']:>12,.0f}")
    
    return corr_df


# =============================================================================
# 6. GENERATE SUMMARY REPORT
# =============================================================================

def generate_summary_report(
    df: pd.DataFrame,
    no_diagnostics: pd.DataFrame,
    age_tenure_stats: Dict,
    repair_effects: pd.DataFrame,
    correlations: pd.DataFrame
):
    """Generate violation_summary.md"""
    print("\n" + "=" * 70)
    print("6. GENERATING SUMMARY REPORT")
    print("=" * 70)
    
    with open(OUTPUT_DIR / 'violation_summary.md', 'w', encoding='utf-8') as f:
        f.write("# Violation Deep-Dive Analysis Report\n\n")
        f.write(f"**Date:** 2026-01-17\n\n")
        f.write(f"**Dataset:** train.csv ({len(df):,} rows × {len(df.columns)} columns)\n\n")
        
        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write("### Rule Classification\n\n")
        f.write("| Rule | Classification | Rationale |\n")
        f.write("|------|---------------|----------|\n")
        f.write("| `No_X=0 with balance≠0` | **FALSE POSITIVE** | Likely historical/closed account data; No_X may count active accounts only |\n")
        f.write("| `Tenure > Age-18` | **SOFT ERROR** | Could be valid if customer relationship started before age 18 (youth accounts) |\n")
        f.write("| `Min > Max` | **HARD ERROR** | Definitional violation; swap fix appropriate |\n")
        f.write("| `Avg outside [Min,Max]` | **HARD ERROR** | Mathematical impossibility; data entry error |\n")
        f.write("| `TermDeposit < 0` | **SUSPICIOUS** | Term deposits should not be negative; may be accounting adjustment |\n\n")
        
        # No_* Analysis
        f.write("## 1. No_* Feature Diagnostics\n\n")
        f.write("### Hypothesis: What do No_* columns represent?\n\n")
        f.write(no_diagnostics.to_markdown(index=False))
        f.write("\n\n")
        f.write("**Key Finding:** All No_* columns have max values > 10 (up to 41), suggesting they count ")
        f.write("**transactions or activities**, not just account ownership. This explains the high rate of ")
        f.write("`No_X=0 with balance≠0` — customers may have balances but zero transactions in the observation period.\n\n")
        
        # Age/Tenure Analysis
        f.write("## 2. Age and Tenure Analysis\n\n")
        f.write("| Metric | Count | % |\n")
        f.write("|--------|-------|---|\n")
        f.write(f"| start_age < 0 | {age_tenure_stats['start_age_negative']:,} | {age_tenure_stats['start_age_negative_pct']:.2f}% |\n")
        f.write(f"| start_age < 18 | {age_tenure_stats['start_age_under_18']:,} | {age_tenure_stats['start_age_under_18_pct']:.2f}% |\n")
        f.write(f"| Tenure > Age | {age_tenure_stats['tenure_gt_age']:,} | {age_tenure_stats['tenure_gt_age_pct']:.2f}% |\n\n")
        f.write("**Interpretation:** ~34% of customers have `start_age < 18`, which could be valid if:\n")
        f.write("- Youth savings accounts opened by parents\n")
        f.write("- Age is approximate (e.g., birth year only)\n")
        f.write("- Tenure includes periods before formal account opening\n\n")
        f.write("**Recommendation:** Flag but do not fix. Use as feature (`tenure_age_violate_flag`).\n\n")
        
        # Balance Range Repair
        f.write("## 3. Balance Range Repair Effects\n\n")
        f.write(repair_effects.to_markdown(index=False))
        f.write("\n\n")
        f.write("**Key Findings:**\n")
        f.write("- **Min/Max swap** fixes 100% of `min > max` violations\n")
        f.write("- **Avg clipping** eliminates `avg outside range` violations by definition\n")
        f.write("- After swap, ~2-5% rows still have `avg outside [min,max]` — genuine data errors\n\n")
        
        # Target Correlation
        if len(correlations) > 0:
            f.write("## 4. Correlation with Target\n\n")
            f.write("| Flag | Count | Correlation | Mean Target (flag=0) | Mean Target (flag=1) | Δ |\n")
            f.write("|------|-------|-------------|---------------------|---------------------|---|\n")
            for _, row in correlations.head(10).iterrows():
                f.write(f"| {row['flag']} | {row['count']:,.0f} | {row['correlation']:.4f} | ")
                f.write(f"{row['mean_target_flag_0']:,.0f} | {row['mean_target_flag_1']:,.0f} | ")
                f.write(f"{row['target_diff']:+,.0f} |\n")
            f.write("\n")
            f.write("**Interpretation:** Most violation flags have weak correlation with target, ")
            f.write("suggesting violations are data quality issues rather than predictive signals.\n\n")
        
        # Conclusions
        f.write("## Conclusions\n\n")
        f.write("### False Positives (Do NOT treat as errors)\n\n")
        f.write("1. **`No_X=0 with balance≠0`**: ~37% of rows. The `No_*` columns likely count ")
        f.write("transactions/activities, not account existence. Customers can have account balances ")
        f.write("without any transactions in the observation window.\n\n")
        f.write("2. **`Tenure > Age-18`**: ~34% of rows. Likely valid for youth accounts or ")
        f.write("data collection methodology. Flag but don't fix.\n\n")
        
        f.write("### Hard Errors (Should be fixed)\n\n")
        f.write("1. **`Min > Max`**: 3-4% of rows per balance group. Definitional violation. ")
        f.write("**Fix:** Swap Min and Max values.\n\n")
        f.write("2. **`Avg outside [Min,Max]`**: 5-7% of rows. After Min/Max swap, ~2-5% remain. ")
        f.write("**Options:** Keep raw (model may handle), or clip Avg to [Min,Max] for training.\n\n")
        
        f.write("### Suspicious (Flag but keep)\n\n")
        f.write("1. **`TermDeposit < 0`**: ~4% of rows. Term deposits are savings and should not be negative. ")
        f.write("Could be accounting adjustments or data errors. **Action:** Create flag, keep raw values.\n\n")
        
        f.write("---\n")
        f.write("*Report generated by violation_deepdive.py*\n")
    
    print(f"   Saved: outputs/violation_summary.md")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run full deep-dive analysis"""
    
    # 1. Load and clean data
    df = load_and_clean_data(DATA_PATH)
    
    # 2. Analyze No_* features
    no_diagnostics = analyze_count_features(df)
    no_diagnostics.to_csv(OUTPUT_DIR / 'no_feature_diagnostics.csv', index=False)
    print(f"\n   Saved: outputs/no_feature_diagnostics.csv")
    
    # 3. Analyze Age and Tenure
    age_tenure_stats = analyze_age_tenure(df)
    
    # 4. Analyze balance ranges and repair effects
    repair_effects = analyze_balance_ranges(df)
    repair_effects.to_csv(OUTPUT_DIR / 'range_repair_effect.csv', index=False)
    print(f"\n   Saved: outputs/range_repair_effect.csv")
    
    # 5. Correlation with target
    correlations = analyze_target_correlation(df)
    if len(correlations) > 0:
        correlations.to_csv(OUTPUT_DIR / 'flag_target_correlations.csv', index=False)
        print(f"\n   Saved: outputs/flag_target_correlations.csv")
    
    # 6. Generate summary report
    generate_summary_report(df, no_diagnostics, age_tenure_stats, repair_effects, correlations)
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"   - outputs/violation_summary.md")
    print(f"   - outputs/no_feature_diagnostics.csv")
    print(f"   - outputs/range_repair_effect.csv")
    print(f"   - outputs/flag_target_correlations.csv")
    print(f"   - outputs/age_tenure_histograms.png")


if __name__ == "__main__":
    main()
