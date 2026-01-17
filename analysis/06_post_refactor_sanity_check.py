"""
Post-Refactor Sanity Check
===========================
Comprehensive validation of refactored rules on train.csv.

Outputs:
- outputs/post_refactor_flag_rates.csv
- outputs/post_refactor_overlap.csv
- outputs/post_refactor_repair_effect.csv
- outputs/post_refactor_worst_cases.csv

Author: Data Science Team
Date: 2026-01-17
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from validation.violation_refactor import (
    clean_columns,
    build_balance_bounds,
    avg_outside_bounds,
    tenure_rules,
    termdeposit_negative_rules,
)

# Constants
PREFIXES = ['CurrentAccount', 'TermDeposit', 'Loan']
TOLERANCE = 1e-6


def print_header(title: str) -> None:
    """Print formatted section header"""
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subheader(title: str) -> None:
    """Print formatted subsection header"""
    print()
    print(f"  ── {title} ──")


def apply_full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all refactored validation rules"""
    # Step 1: Clean columns
    df, _ = clean_columns(df)
    
    # Step 2: Build bounds for each prefix
    for prefix in PREFIXES:
        df = build_balance_bounds(df, prefix)
    
    # Step 3: Check avg outside bounds
    for prefix in PREFIXES:
        df = avg_outside_bounds(df, prefix)
    
    # Step 4: Tenure rules
    df = tenure_rules(df)
    
    # Step 5: TermDeposit negative rules
    df = termdeposit_negative_rules(df)
    
    return df


def section_1_flag_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Section 1: Compute and display flag rates"""
    print_header("1) SANITY RATES - Flag Frequencies")
    
    n_rows = len(df)
    rates: Dict[str, Any] = {'metric': [], 'count': [], 'rate_pct': []}
    
    def add_rate(name: str, count: int) -> None:
        rates['metric'].append(name)
        rates['count'].append(count)
        rates['rate_pct'].append(100 * count / n_rows)
    
    add_rate('n_rows', n_rows)
    
    # Per-prefix flags
    for prefix in PREFIXES:
        print_subheader(prefix)
        
        col_min_gt_max = f'flag_{prefix}_min_gt_max'
        col_avg_outside = f'flag_{prefix}_avg_outside'
        
        cnt_min_gt_max = df[col_min_gt_max].sum()
        cnt_avg_outside = df[col_avg_outside].sum()
        
        add_rate(col_min_gt_max, cnt_min_gt_max)
        add_rate(col_avg_outside, cnt_avg_outside)
        
        print(f"    {col_min_gt_max:45s}: {cnt_min_gt_max:>6,} ({100*cnt_min_gt_max/n_rows:>5.2f}%)")
        print(f"    {col_avg_outside:45s}: {cnt_avg_outside:>6,} ({100*cnt_avg_outside/n_rows:>5.2f}%)")
        
        # CurrentAccount split into mild vs extreme
        if prefix == 'CurrentAccount':
            col_mild = f'flag_{prefix}_avg_outside_mild'
            col_extreme = f'flag_{prefix}_avg_outside_extreme'
            
            if col_mild in df.columns and col_extreme in df.columns:
                cnt_mild = df[col_mild].sum()
                cnt_extreme = df[col_extreme].sum()
                
                add_rate(col_mild, cnt_mild)
                add_rate(col_extreme, cnt_extreme)
                
                print(f"      → {col_mild:43s}: {cnt_mild:>6,} ({100*cnt_mild/n_rows:>5.2f}%)")
                print(f"      → {col_extreme:43s}: {cnt_extreme:>6,} ({100*cnt_extreme/n_rows:>5.2f}%)")
    
    # Tenure flags
    print_subheader("Tenure")
    
    cnt_tenure_gt_age = df['flag_tenure_gt_age'].sum()
    cnt_start_age_lt18 = df['flag_start_age_lt18'].sum()
    
    # Use start_age_years if available, otherwise start_age
    start_age_col = 'start_age_years' if 'start_age_years' in df.columns else 'start_age'
    cnt_start_age_neg = (df[start_age_col] < 0).sum()
    
    add_rate('flag_tenure_gt_age', cnt_tenure_gt_age)
    add_rate('flag_start_age_lt18', cnt_start_age_lt18)
    add_rate('start_age_negative', cnt_start_age_neg)
    
    print(f"    {'flag_tenure_gt_age':45s}: {cnt_tenure_gt_age:>6,} ({100*cnt_tenure_gt_age/n_rows:>5.2f}%)")
    print(f"    {'flag_start_age_lt18':45s}: {cnt_start_age_lt18:>6,} ({100*cnt_start_age_lt18/n_rows:>5.2f}%)")
    print(f"    {'start_age_years < 0 (CRITICAL)':45s}: {cnt_start_age_neg:>6,} ({100*cnt_start_age_neg/n_rows:>5.2f}%)")
    
    # TermDeposit negative
    print_subheader("TermDeposit Negative")
    
    cnt_td_neg = df['flag_termdeposit_negative_any'].sum()
    add_rate('flag_termdeposit_negative_any', cnt_td_neg)
    
    print(f"    {'flag_termdeposit_negative_any':40s}: {cnt_td_neg:>6,} ({100*cnt_td_neg/n_rows:>5.2f}%)")
    
    return pd.DataFrame(rates)


def section_2_overlap_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Section 2: Compute conditional probabilities and overlaps"""
    print_header("2) OVERLAP ANALYSIS - Conditional Probabilities")
    
    n_rows = len(df)
    overlaps: List[Dict[str, Any]] = []
    
    # Per-prefix overlaps
    for prefix in PREFIXES:
        print_subheader(prefix)
        
        col_min = f'flag_{prefix}_min_gt_max'
        col_avg = f'flag_{prefix}_avg_outside'
        
        n_min = df[col_min].sum()
        n_avg = df[col_avg].sum()
        n_both = ((df[col_min] == 1) & (df[col_avg] == 1)).sum()
        
        # P(avg_outside=1 | min_gt_max=1)
        p_avg_given_min = n_both / n_min if n_min > 0 else 0
        # P(min_gt_max=1 | avg_outside=1)
        p_min_given_avg = n_both / n_avg if n_avg > 0 else 0
        
        overlaps.append({
            'prefix': prefix,
            'metric': 'P(avg_outside=1 | min_gt_max=1)',
            'value': p_avg_given_min,
            'count_joint': n_both,
            'count_condition': n_min,
        })
        overlaps.append({
            'prefix': prefix,
            'metric': 'P(min_gt_max=1 | avg_outside=1)',
            'value': p_min_given_avg,
            'count_joint': n_both,
            'count_condition': n_avg,
        })
        
        print(f"    P(avg_outside=1 | min_gt_max=1) = {p_avg_given_min:.4f} ({n_both:,}/{n_min:,})")
        print(f"    P(min_gt_max=1 | avg_outside=1) = {p_min_given_avg:.4f} ({n_both:,}/{n_avg:,})")
        print(f"    Joint count (both=1): {n_both:,}")
    
    # Tenure overlaps
    print_subheader("Tenure Overlap")
    
    n_tenure_gt_age = df['flag_tenure_gt_age'].sum()
    n_start_lt18 = df['flag_start_age_lt18'].sum()
    n_tenure_and_start = ((df['flag_tenure_gt_age'] == 1) & (df['flag_start_age_lt18'] == 1)).sum()
    
    overlaps.append({
        'prefix': 'Tenure',
        'metric': 'count(tenure_gt_age=1 AND start_age_lt18=1)',
        'value': n_tenure_and_start,
        'count_joint': n_tenure_and_start,
        'count_condition': n_tenure_gt_age,
    })
    
    print(f"    count(tenure_gt_age=1 AND start_age_lt18=1): {n_tenure_and_start:,}")
    print(f"    (This means {100*n_tenure_and_start/n_tenure_gt_age:.1f}% of tenure_gt_age also have start_age<18)" if n_tenure_gt_age > 0 else "")
    
    # TermDeposit negative vs avg_outside
    print_subheader("TermDeposit Negative vs Avg Outside")
    
    n_td_neg = df['flag_termdeposit_negative_any'].sum()
    n_td_avg = df['flag_TermDeposit_avg_outside'].sum()
    n_td_both = ((df['flag_termdeposit_negative_any'] == 1) & (df['flag_TermDeposit_avg_outside'] == 1)).sum()
    
    p_neg_given_avg = n_td_both / n_td_avg if n_td_avg > 0 else 0
    p_avg_given_neg = n_td_both / n_td_neg if n_td_neg > 0 else 0
    
    overlaps.append({
        'prefix': 'TermDeposit',
        'metric': 'P(negative_any=1 | avg_outside=1)',
        'value': p_neg_given_avg,
        'count_joint': n_td_both,
        'count_condition': n_td_avg,
    })
    overlaps.append({
        'prefix': 'TermDeposit',
        'metric': 'P(avg_outside=1 | negative_any=1)',
        'value': p_avg_given_neg,
        'count_joint': n_td_both,
        'count_condition': n_td_neg,
    })
    
    print(f"    P(negative_any=1 | avg_outside=1) = {p_neg_given_avg:.4f} ({n_td_both:,}/{n_td_avg:,})")
    print(f"    P(avg_outside=1 | negative_any=1) = {p_avg_given_neg:.4f} ({n_td_both:,}/{n_td_neg:,})")
    
    return pd.DataFrame(overlaps)


def section_3_repair_effect(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Section 3: Analyze repair effect (clipping behavior)"""
    print_header("3) REPAIR EFFECT - Clipping Analysis")
    
    n_rows = len(df)
    repair_stats: List[Dict[str, Any]] = []
    clip_warnings: Dict[str, int] = {}
    violations_outside_bounds: int = 0
    
    for prefix in PREFIXES:
        print_subheader(prefix)
        
        col_lower = f'lower_{prefix}'
        col_upper = f'upper_{prefix}'
        col_avg_orig = f'Avg_{prefix}_Balance'
        col_avg2 = f'Avg2_{prefix}'
        
        lower = df[col_lower]
        upper = df[col_upper]
        avg_orig = df[col_avg_orig]
        avg2 = df[col_avg2]
        
        # For CurrentAccount, we only clip mild cases (extreme cases keep original)
        if prefix == 'CurrentAccount':
            col_mild = f'flag_{prefix}_avg_outside_mild'
            col_extreme = f'flag_{prefix}_avg_outside_extreme'
            
            if col_mild in df.columns and col_extreme in df.columns:
                mild_count = df[col_mild].sum()
                extreme_count = df[col_extreme].sum()
                
                print(f"    CurrentAccount split:")
                print(f"      Mild (clipped):   {mild_count:>6,} ({100*mild_count/n_rows:.2f}%)")
                print(f"      Extreme (kept):   {extreme_count:>6,} ({100*extreme_count/n_rows:.2f}%)")
                
                # For extreme cases, Avg2 == Avg (no clipping)
                # For mild cases, Avg2 is clipped
                # So clipping rate = mild_count (not total outside)
                clipped_total = mild_count
                rate_clip_total = 100 * clipped_total / n_rows
                clip_warnings[prefix] = clipped_total
                
                print(f"    Actual clipping rate: {rate_clip_total:.2f}% (mild only)")
        else:
            # TermDeposit & Loan: full clipping as before
            # Verify: avg2 should be within [lower, upper]
            outside_lower = (avg2 < lower - TOLERANCE).sum()
            outside_upper = (avg2 > upper + TOLERANCE).sum()
            outside_total = outside_lower + outside_upper
            violations_outside_bounds += outside_total
            
            print(f"    Rows with Avg2 < lower - tol: {outside_lower:,}")
            print(f"    Rows with Avg2 > upper + tol: {outside_upper:,}")
            
            if outside_total > 0:
                print(f"    ⚠️  VIOLATION: {outside_total:,} rows have Avg2 outside bounds!")
            else:
                print(f"    ✓ All Avg2 values within bounds")
            
            # Clipping rates
            clipped_to_lower = (np.abs(avg2 - lower) < TOLERANCE).sum()
            clipped_to_upper = (np.abs(avg2 - upper) < TOLERANCE).sum()
            # Exclude cases where lower == upper (naturally at boundary)
            range_zero = (np.abs(upper - lower) < TOLERANCE).sum()
            
            clipped_total = clipped_to_lower + clipped_to_upper - range_zero  # Avoid double-count
            clipped_total = max(0, clipped_total)
            
            rate_clip_lower = 100 * clipped_to_lower / n_rows
            rate_clip_upper = 100 * clipped_to_upper / n_rows
            rate_clip_total = 100 * clipped_total / n_rows
            
            clip_warnings[prefix] = clipped_total
            
            print(f"    rate(Avg2 == lower): {rate_clip_lower:>5.2f}% ({clipped_to_lower:,} rows)")
            print(f"    rate(Avg2 == upper): {rate_clip_upper:>5.2f}% ({clipped_to_upper:,} rows)")
            print(f"    Total clipped (excl. zero-range): {rate_clip_total:>5.2f}% ({clipped_total:,} rows)")
        
        # Descriptive stats of (avg - avg2)
        diff = avg_orig - avg2
        diff_abs = np.abs(diff)
        
        stats_dict = {
            'prefix': prefix,
            'violations_outside_bounds': 0 if prefix == 'CurrentAccount' else outside_total,
            'clipped_total': clipped_total if prefix != 'CurrentAccount' else df.get(f'flag_{prefix}_avg_outside_mild', pd.Series([0])).sum(),
            'clipped_total_rate_pct': rate_clip_total if prefix != 'CurrentAccount' else 100 * df.get(f'flag_{prefix}_avg_outside_mild', pd.Series([0])).sum() / n_rows,
            'diff_mean': diff.mean(),
            'diff_median': diff.median(),
            'diff_p95': diff.quantile(0.95),
            'diff_max_abs': diff_abs.max(),
        }
        repair_stats.append(stats_dict)
        
        print()
        print(f"    Diff (Avg - Avg2) statistics:")
        print(f"      mean:    {diff.mean():>12,.2f}")
        print(f"      median:  {diff.median():>12,.2f}")
        print(f"      p95:     {diff.quantile(0.95):>12,.2f}")
        print(f"      max|diff|: {diff_abs.max():>12,.2f}")
    
    return pd.DataFrame(repair_stats), {'violations': violations_outside_bounds, 'clips': clip_warnings}


def section_4_distribution_view(df: pd.DataFrame) -> None:
    """Section 4: Distribution quick view (text-only)"""
    print_header("4) DISTRIBUTION QUICK VIEW - Descriptive Stats")
    
    for prefix in PREFIXES:
        print_subheader(prefix)
        
        cols = [
            f'lower_{prefix}',
            f'upper_{prefix}',
            f'Avg_{prefix}_Balance',
            f'Avg2_{prefix}',
        ]
        
        desc = df[cols].describe().T[['mean', '50%', 'min', 'max', 'std']]
        desc.columns = ['mean', 'median', 'min', 'max', 'std']
        
        # Format with thousands separator
        for col in desc.columns:
            desc[col] = desc[col].apply(lambda x: f'{x:>14,.2f}')
        
        print(desc.to_string())
    
    # Tenure
    print_subheader("Tenure")
    
    # Use start_age_years if available
    start_age_col = 'start_age_years' if 'start_age_years' in df.columns else 'start_age'
    tenure_cols = ['Age', 'Tenure', 'Tenure_years', start_age_col] if 'Tenure_years' in df.columns else ['Age', 'Tenure', start_age_col]
    tenure_cols = [c for c in tenure_cols if c in df.columns]
    
    desc = df[tenure_cols].describe().T[['mean', '50%', 'min', 'max', 'std']]
    desc.columns = ['mean', 'median', 'min', 'max', 'std']
    
    for col in desc.columns:
        desc[col] = desc[col].apply(lambda x: f'{x:>10,.2f}')
    
    print(desc.to_string())


def section_5_worst_cases(df: pd.DataFrame, top_n: int = 200) -> pd.DataFrame:
    """Section 5: Export worst cases for debugging"""
    print_header("5) WORST CASES - Top 200 by |Avg - Avg2|")
    
    # Compute max diff across all prefixes
    max_diffs = []
    for prefix in PREFIXES:
        col_avg = f'Avg_{prefix}_Balance'
        col_avg2 = f'Avg2_{prefix}'
        diff = np.abs(df[col_avg] - df[col_avg2])
        max_diffs.append(diff)
    
    df = df.copy()
    df['_max_abs_diff'] = pd.concat(max_diffs, axis=1).max(axis=1)
    
    # Sort and select top N
    worst = df.nlargest(top_n, '_max_abs_diff')
    
    # Select columns to export
    export_cols = []
    
    # Customer ID if exists
    if 'Customer_number' in df.columns:
        export_cols.append('Customer_number')
    
    # Tenure-related
    export_cols.extend(['Age', 'Tenure', 'start_age'])
    
    # Per-prefix columns
    for prefix in PREFIXES:
        export_cols.extend([
            f'Min_{prefix}_Balance',
            f'Avg_{prefix}_Balance',
            f'Max_{prefix}_Balance',
            f'lower_{prefix}',
            f'upper_{prefix}',
            f'Avg2_{prefix}',
            f'flag_{prefix}_min_gt_max',
            f'flag_{prefix}_avg_outside',
        ])
    
    # Tenure flags
    export_cols.extend(['flag_tenure_gt_age', 'flag_start_age_lt18'])
    
    # TermDeposit negative flag
    export_cols.append('flag_termdeposit_negative_any')
    
    # Max diff
    export_cols.append('_max_abs_diff')
    
    # Filter to existing columns
    export_cols = [c for c in export_cols if c in worst.columns]
    
    worst_export = worst[export_cols].copy()
    worst_export = worst_export.rename(columns={'_max_abs_diff': 'max_abs_diff'})
    
    print(f"    Exporting top {top_n} rows by max|Avg - Avg2|")
    print(f"    Max diff in worst case: {df['_max_abs_diff'].max():,.2f}")
    print(f"    Columns exported: {len(export_cols)}")
    
    # Preview
    print()
    print("    Top 5 preview:")
    preview = worst_export.head(5)[['Age', 'Tenure', 'start_age', 'max_abs_diff']].copy()
    for col in ['max_abs_diff']:
        preview[col] = preview[col].apply(lambda x: f'{x:,.2f}')
    print(preview.to_string(index=False))
    
    return worst_export


def section_6_conclusions(
    df: pd.DataFrame,
    repair_info: Dict[str, Any],
) -> None:
    """Section 6: Automated conclusions and warnings"""
    print_header("6) AUTOMATED CONCLUSIONS")
    
    n_rows = len(df)
    warnings: List[str] = []
    
    # Check tenure_gt_age rate
    rate_tenure_gt_age = 100 * df['flag_tenure_gt_age'].sum() / n_rows
    if rate_tenure_gt_age > 0.1:
        warnings.append(f"⚠️  WARNING: tenure_gt_age unusually high ({rate_tenure_gt_age:.2f}% > 0.1%)")
    
    # Check clipping rates
    for prefix, clip_count in repair_info['clips'].items():
        clip_rate = 100 * clip_count / n_rows
        if clip_rate > 5:
            warnings.append(f"⚠️  WARNING: {prefix} has too much clipping ({clip_rate:.2f}% > 5%) - check semantics")
    
    # Check violations
    violations = repair_info['violations']
    
    # Print results
    if warnings:
        for w in warnings:
            print(f"    {w}")
    else:
        print("    ✓ All sanity checks passed!")
    
    print()
    print(f"    Total violations (Avg2 outside bounds): {violations}")
    
    # Raise assertion if violations exist
    if violations > 0:
        raise AssertionError(f"CRITICAL: {violations} rows have Avg2 outside [lower, upper] bounds!")
    
    print()
    print("    " + "=" * 50)
    print("    ✓ SANITY CHECK COMPLETE - NO CRITICAL ISSUES")
    print("    " + "=" * 50)


def main() -> None:
    """Main entry point"""
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " POST-REFACTOR SANITY CHECK ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Create output directory
    output_dir = ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    
    # ─────────────────────────────────────────────────────────────────
    # 0) Input / Setup
    # ─────────────────────────────────────────────────────────────────
    print_header("0) INPUT / SETUP")
    
    data_path = ROOT / 'data' / 'train.csv'
    print(f"    Loading: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"    Loaded: {len(df):,} rows × {len(df.columns)} columns")
    
    # Apply full pipeline
    print(f"    Applying refactored validation pipeline...")
    df = apply_full_pipeline(df)
    print(f"    After pipeline: {len(df):,} rows × {len(df.columns)} columns")
    
    # Verify original columns preserved
    orig_cols = ['Min_CurrentAccount_Balance', 'Max_CurrentAccount_Balance', 'Avg_CurrentAccount_Balance']
    for col in orig_cols:
        assert col in df.columns, f"Original column {col} missing!"
    print(f"    ✓ Original columns preserved")
    
    # ─────────────────────────────────────────────────────────────────
    # 1) Sanity rates
    # ─────────────────────────────────────────────────────────────────
    rates_df = section_1_flag_rates(df)
    rates_path = output_dir / 'post_refactor_flag_rates.csv'
    rates_df.to_csv(rates_path, index=False)
    print(f"\n    ✓ Exported: {rates_path}")
    
    # ─────────────────────────────────────────────────────────────────
    # 2) Overlap analysis
    # ─────────────────────────────────────────────────────────────────
    overlap_df = section_2_overlap_analysis(df)
    overlap_path = output_dir / 'post_refactor_overlap.csv'
    overlap_df.to_csv(overlap_path, index=False)
    print(f"\n    ✓ Exported: {overlap_path}")
    
    # ─────────────────────────────────────────────────────────────────
    # 3) Repair effect
    # ─────────────────────────────────────────────────────────────────
    repair_df, repair_info = section_3_repair_effect(df)
    repair_path = output_dir / 'post_refactor_repair_effect.csv'
    repair_df.to_csv(repair_path, index=False)
    print(f"\n    ✓ Exported: {repair_path}")
    
    # ─────────────────────────────────────────────────────────────────
    # 4) Distribution quick view
    # ─────────────────────────────────────────────────────────────────
    section_4_distribution_view(df)
    
    # ─────────────────────────────────────────────────────────────────
    # 5) Worst cases
    # ─────────────────────────────────────────────────────────────────
    worst_df = section_5_worst_cases(df, top_n=200)
    worst_path = output_dir / 'post_refactor_worst_cases.csv'
    worst_df.to_csv(worst_path, index=False)
    print(f"\n    ✓ Exported: {worst_path}")
    
    # ─────────────────────────────────────────────────────────────────
    # 6) Conclusions
    # ─────────────────────────────────────────────────────────────────
    section_6_conclusions(df, repair_info)
    
    # Final summary
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " OUTPUT FILES ".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  1. {rates_path.name:<60}  ║")
    print(f"║  2. {overlap_path.name:<60}  ║")
    print(f"║  3. {repair_path.name:<60}  ║")
    print(f"║  4. {worst_path.name:<60}  ║")
    print("╚" + "═" * 68 + "╝")


if __name__ == "__main__":
    main()
