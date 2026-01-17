"""
CurrentAccount Avg Outside Deep-Dive (No Swap Cases)
=====================================================
Analyze cases where Avg is outside bounds but Min/Max are NOT swapped.

This helps understand the semantic reason for avg_outside:
- Scale mismatch (Avg >> Max)
- Window mismatch (Avg slightly outside range)

Author: Data Science Team
Date: 2026-01-17
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from validation.violation_refactor import (
    clean_columns,
    build_balance_bounds,
    avg_outside_bounds,
    tenure_rules,
    termdeposit_negative_rules,
)

PREFIXES = ['CurrentAccount', 'TermDeposit', 'Loan']


def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def apply_full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all validation rules"""
    df, _ = clean_columns(df)
    for prefix in PREFIXES:
        df = build_balance_bounds(df, prefix)
        df = avg_outside_bounds(df, prefix)
    df = tenure_rules(df)  # Will auto-detect unit
    df = termdeposit_negative_rules(df)
    return df


def main() -> None:
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " CURRENTACCOUNT AVG_OUTSIDE DEEP-DIVE (NO SWAP) ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Create output directory
    output_dir = ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    
    # Load and process data
    print_header("0) LOAD & PROCESS")
    
    data_path = ROOT / 'data' / 'train.csv'
    df = pd.read_csv(data_path)
    n_total = len(df)
    print(f"    Loaded: {n_total:,} rows")
    
    df = apply_full_pipeline(df)
    print(f"    After pipeline: {len(df.columns)} columns")
    
    # ─────────────────────────────────────────────────────────────────
    # 1) Filter group G: avg_outside=1 AND min_gt_max=0
    # ─────────────────────────────────────────────────────────────────
    print_header("1) FILTER GROUP G (avg_outside=1 AND min_gt_max=0)")
    
    mask_avg_outside = df['flag_CurrentAccount_avg_outside'] == 1
    mask_min_gt_max = df['flag_CurrentAccount_min_gt_max'] == 1
    
    # G = avg_outside but NOT due to swap
    mask_G = mask_avg_outside & ~mask_min_gt_max
    G = df[mask_G].copy()
    
    n_avg_outside = mask_avg_outside.sum()
    n_no_swap = mask_G.sum()
    n_with_swap = (mask_avg_outside & mask_min_gt_max).sum()
    
    print(f"    Total avg_outside:          {n_avg_outside:>6,} ({100*n_avg_outside/n_total:.2f}%)")
    print(f"    Due to swap (min_gt_max=1): {n_with_swap:>6,} ({100*n_with_swap/n_total:.2f}%)")
    print(f"    NOT due to swap (Group G):  {n_no_swap:>6,} ({100*n_no_swap/n_total:.2f}%)")
    
    if n_no_swap == 0:
        print("    ⚠️  No cases in Group G, all avg_outside are due to swap!")
        return
    
    # ─────────────────────────────────────────────────────────────────
    # 2) Sign pattern breakdown
    # ─────────────────────────────────────────────────────────────────
    print_header("2) SIGN PATTERN BREAKDOWN")
    
    def sign_label(x: float) -> str:
        if x > 0:
            return '+'
        elif x < 0:
            return '-'
        else:
            return '0'
    
    G['sign_Min'] = G['Min_CurrentAccount_Balance'].apply(sign_label)
    G['sign_Avg'] = G['Avg_CurrentAccount_Balance'].apply(sign_label)
    G['sign_Max'] = G['Max_CurrentAccount_Balance'].apply(sign_label)
    G['sign_pattern'] = G['sign_Min'] + G['sign_Avg'] + G['sign_Max']
    
    pattern_counts = G['sign_pattern'].value_counts()
    
    print(f"\n    Sign Pattern (Min, Avg, Max):")
    print(f"    {'Pattern':10s} {'Count':>8s} {'Pct(G)':>8s} {'Pct(All)':>10s}")
    print(f"    {'-'*10} {'-'*8} {'-'*8} {'-'*10}")
    
    for pattern, count in pattern_counts.items():
        print(f"    {pattern:10s} {count:>8,} {100*count/n_no_swap:>7.2f}% {100*count/n_total:>9.4f}%")
    
    # ─────────────────────────────────────────────────────────────────
    # 3) Ratio statistics
    # ─────────────────────────────────────────────────────────────────
    print_header("3) RATIO STATISTICS")
    
    eps = 1e-9
    
    # r1 = Avg / upper (scale indicator)
    G['r1'] = G['Avg_CurrentAccount_Balance'] / (G['upper_CurrentAccount'] + eps)
    
    # r2 = (Avg - lower) / (upper - lower) (position within range)
    range_width = G['upper_CurrentAccount'] - G['lower_CurrentAccount'] + eps
    G['r2'] = (G['Avg_CurrentAccount_Balance'] - G['lower_CurrentAccount']) / range_width
    
    # Handle edge cases
    G['r1'] = G['r1'].replace([np.inf, -np.inf], np.nan)
    G['r2'] = G['r2'].replace([np.inf, -np.inf], np.nan)
    
    print("\n    r1 = Avg / upper_CurrentAccount")
    print("    (Scale indicator: r1 >> 1 means Avg much larger than upper)")
    print(f"      p50:  {G['r1'].quantile(0.50):>10.4f}")
    print(f"      p90:  {G['r1'].quantile(0.90):>10.4f}")
    print(f"      p99:  {G['r1'].quantile(0.99):>10.4f}")
    print(f"      max:  {G['r1'].max():>10.4f}")
    print(f"      min:  {G['r1'].min():>10.4f}")
    
    print("\n    r2 = (Avg - lower) / (upper - lower)")
    print("    (Position indicator: r2 > 1 means Avg above upper, r2 < 0 means below lower)")
    print(f"      p50:  {G['r2'].quantile(0.50):>10.4f}")
    print(f"      p90:  {G['r2'].quantile(0.90):>10.4f}")
    print(f"      p99:  {G['r2'].quantile(0.99):>10.4f}")
    print(f"      max:  {G['r2'].max():>10.4f}")
    print(f"      min:  {G['r2'].min():>10.4f}")
    
    # Breakdown: scale mismatch vs window mismatch
    print("\n    Breakdown by mismatch type:")
    
    # Scale mismatch: r1 > 1.5 or r1 < 0.5
    scale_mismatch = ((G['r1'] > 1.5) | (G['r1'] < 0.5)).sum()
    # Window mismatch: r2 slightly outside [0, 1]
    window_mismatch = ((G['r2'] > 1) & (G['r2'] <= 1.2)) | ((G['r2'] < 0) & (G['r2'] >= -0.2))
    window_mismatch_count = window_mismatch.sum()
    # Severe outside
    severe_outside = ((G['r2'] > 1.2) | (G['r2'] < -0.2)).sum()
    
    print(f"      Scale mismatch (r1 > 1.5 or r1 < 0.5):      {scale_mismatch:>6,} ({100*scale_mismatch/n_no_swap:.1f}%)")
    print(f"      Window mismatch (r2 slightly outside):      {window_mismatch_count:>6,} ({100*window_mismatch_count/n_no_swap:.1f}%)")
    print(f"      Severe outside (r2 far from [0,1]):         {severe_outside:>6,} ({100*severe_outside/n_no_swap:.1f}%)")
    
    # ─────────────────────────────────────────────────────────────────
    # 4) Top 50 by |Avg - Avg2|
    # ─────────────────────────────────────────────────────────────────
    print_header("4) TOP 50 BY |Avg - Avg2|")
    
    G['abs_diff'] = np.abs(G['Avg_CurrentAccount_Balance'] - G['Avg2_CurrentAccount'])
    
    top50 = G.nlargest(50, 'abs_diff')
    
    # Select columns for export
    export_cols = [
        'Min_CurrentAccount_Balance',
        'Avg_CurrentAccount_Balance',
        'Max_CurrentAccount_Balance',
        'lower_CurrentAccount',
        'upper_CurrentAccount',
        'Avg2_CurrentAccount',
        'abs_diff',
        'r1',
        'r2',
        'sign_pattern',
        'flag_CurrentAccount_avg_outside',
        'flag_CurrentAccount_min_gt_max',
    ]
    
    # Add customer number if exists
    if 'Customer_number' in G.columns:
        export_cols.insert(0, 'Customer_number')
    
    top50_export = top50[export_cols].copy()
    
    export_path = output_dir / 'currentaccount_avg_outside_noswap_top50.csv'
    top50_export.to_csv(export_path, index=False)
    print(f"    ✓ Exported: {export_path}")
    
    # Preview
    print("\n    Top 5 preview:")
    preview_cols = ['Avg_CurrentAccount_Balance', 'lower_CurrentAccount', 'upper_CurrentAccount', 'abs_diff', 'r1', 'r2']
    preview = top50.head(5)[preview_cols].copy()
    for col in ['Avg_CurrentAccount_Balance', 'lower_CurrentAccount', 'upper_CurrentAccount', 'abs_diff']:
        preview[col] = preview[col].apply(lambda x: f'{x:,.0f}')
    for col in ['r1', 'r2']:
        preview[col] = preview[col].apply(lambda x: f'{x:.4f}')
    print(preview.to_string(index=False))
    
    # ─────────────────────────────────────────────────────────────────
    # 5) Conclusion
    # ─────────────────────────────────────────────────────────────────
    print_header("5) CONCLUSION")
    
    # Determine dominant case
    total_G = n_no_swap
    
    if scale_mismatch > 0.5 * total_G:
        dominant = "SCALE MISMATCH"
        explanation = "Avg is significantly larger/smaller than the [Min, Max] range suggests"
    elif window_mismatch_count > 0.5 * total_G:
        dominant = "WINDOW MISMATCH"
        explanation = "Avg is just slightly outside the [Min, Max] range (timing issue)"
    elif severe_outside > 0.5 * total_G:
        dominant = "SEVERE OUTSIDE"
        explanation = "Avg is far outside the [Min, Max] range (possible data error)"
    else:
        dominant = "MIXED"
        explanation = "No single dominant pattern; mix of scale and window issues"
    
    print(f"    Dominant case type: {dominant}")
    print(f"    Explanation: {explanation}")
    print()
    
    # Additional insights
    print("    Insights:")
    
    # Check if Avg > Max is more common than Avg < Min
    avg_gt_upper = (G['Avg_CurrentAccount_Balance'] > G['upper_CurrentAccount']).sum()
    avg_lt_lower = (G['Avg_CurrentAccount_Balance'] < G['lower_CurrentAccount']).sum()
    
    print(f"      Avg > upper: {avg_gt_upper:>6,} ({100*avg_gt_upper/total_G:.1f}%)")
    print(f"      Avg < lower: {avg_lt_lower:>6,} ({100*avg_lt_lower/total_G:.1f}%)")
    
    if avg_gt_upper > avg_lt_lower:
        print("      → Avg tends to EXCEED the max bound (customer activity after snapshot?)")
    else:
        print("      → Avg tends to be BELOW the min bound (customer activity before snapshot?)")
    
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " ANALYSIS COMPLETE ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")


if __name__ == "__main__":
    main()
