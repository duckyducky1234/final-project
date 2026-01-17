"""
Fix Violations and Export
==========================
Apply refactored validation rules and export cleaned data.

Usage:
    python analysis/05_fix_violations_and_export.py

Outputs:
    - outputs/train_repaired.csv
    - outputs/violation_refactor_report.md
    - outputs/violation_counts.csv

Author: Data Science Team
Date: 2026-01-17
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import pandas as pd
import numpy as np
from validation.violation_refactor import (
    apply_all_rules,
    export_violation_counts,
    CFG
)
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution function"""
    
    print("=" * 70)
    print("VIOLATION REFACTOR & EXPORT PIPELINE")
    print("=" * 70)
    
    # Paths
    data_dir = Path("data")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    # =========================================================================
    # Load train.csv
    # =========================================================================
    print("\n[1/4] Loading train.csv...")
    train_path = data_dir / "train.csv"
    
    if not train_path.exists():
        logger.error(f"File not found: {train_path}")
        return
    
    df = pd.read_csv(train_path)
    print(f"       Loaded: {len(df):,} rows × {len(df.columns)} columns")
    
    # =========================================================================
    # Apply all validation rules
    # =========================================================================
    print("\n[2/4] Applying refactored validation rules...")
    df_repaired, report = apply_all_rules(df)
    
    # =========================================================================
    # Export train_repaired.csv
    # =========================================================================
    print("\n[3/4] Exporting outputs...")
    
    # 1. train_repaired.csv
    repaired_path = output_dir / "train_repaired.csv"
    df_repaired.to_csv(repaired_path, index=False)
    print(f"       ✓ {repaired_path} ({len(df_repaired.columns)} columns)")
    
    # 2. violation_counts.csv
    counts_path = output_dir / "violation_counts.csv"
    counts_df = export_violation_counts(df_repaired, counts_path)
    print(f"       ✓ {counts_path}")
    
    # 3. Report already saved by generate_new_violation_report
    
    # =========================================================================
    # Print Summary
    # =========================================================================
    print("\n[4/4] Summary Report")
    print("=" * 70)
    
    summary = report['summary']
    print(f"\n   DATASET STATISTICS")
    print(f"   {'─' * 40}")
    print(f"   Total rows:           {summary['n_rows']:>12,}")
    print(f"   Original columns:     {len(df.columns):>12}")
    print(f"   Repaired columns:     {len(df_repaired.columns):>12}")
    
    # Count new columns
    new_cols = set(df_repaired.columns) - set(df.columns)
    flag_cols = [c for c in new_cols if c.startswith('flag_')]
    bound_cols = [c for c in new_cols if c.startswith('lower_') or c.startswith('upper_')]
    avg2_cols = [c for c in new_cols if c.startswith('Avg2_')]
    slog_cols = [c for c in new_cols if c.startswith('slog_')]
    other_cols = [c for c in new_cols if c not in flag_cols + bound_cols + avg2_cols + slog_cols]
    
    print(f"\n   NEW COLUMNS ADDED")
    print(f"   {'─' * 40}")
    print(f"   Flag columns:         {len(flag_cols):>12}")
    print(f"   Bound columns:        {len(bound_cols):>12}")
    print(f"   Repaired Avg columns: {len(avg2_cols):>12}")
    print(f"   Signed-log columns:   {len(slog_cols):>12}")
    print(f"   Other columns:        {len(other_cols):>12}")
    
    print(f"\n   VIOLATION SUMMARY")
    print(f"   {'─' * 40}")
    print(f"   HARD inconsistencies: {summary['hard_any']:>12,} ({summary['hard_any']/summary['n_rows']*100:.2f}%)")
    print(f"   SOFT flags:           {summary['soft_any']:>12,} ({summary['soft_any']/summary['n_rows']*100:.2f}%)")
    print(f"   SUSPICIOUS flags:     {summary['suspicious_any']:>12,} ({summary['suspicious_any']/summary['n_rows']*100:.2f}%)")
    
    # Detail counts by category
    print(f"\n   HARD INCONSISTENCIES (Detail)")
    print(f"   {'─' * 40}")
    for _, row in counts_df[counts_df['category'] == 'HARD'].iterrows():
        print(f"   {row['flag']:<35} {row['count']:>8,} ({row['pct']:.2f}%)")
    
    print(f"\n   SOFT FLAGS (Detail)")
    print(f"   {'─' * 40}")
    for _, row in counts_df[counts_df['category'] == 'SOFT'].iterrows():
        print(f"   {row['flag']:<35} {row['count']:>8,} ({row['pct']:.2f}%)")
    
    print(f"\n   SUSPICIOUS FLAGS (Detail)")
    print(f"   {'─' * 40}")
    for _, row in counts_df[counts_df['category'] == 'SUSPICIOUS'].iterrows():
        print(f"   {row['flag']:<35} {row['count']:>8,} ({row['pct']:.2f}%)")
    
    # Top 10 overlap pairs
    print(f"\n   TOP 10 OVERLAP PAIRS")
    print(f"   {'─' * 40}")
    overlaps = report.get('overlaps', {})
    if overlaps:
        sorted_overlaps = sorted(overlaps.items(), key=lambda x: -x[1])[:10]
        for pair, count in sorted_overlaps:
            pct = count / summary['n_rows'] * 100
            print(f"   {pair}")
            print(f"      → {count:,} rows ({pct:.2f}%)")
    else:
        print("   No significant overlaps detected")
    
    print("\n" + "=" * 70)
    print("EXPORT COMPLETE")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"   - outputs/train_repaired.csv")
    print(f"   - outputs/violation_refactor_report.md")
    print(f"   - outputs/violation_counts.csv")
    
    return df_repaired, report


if __name__ == "__main__":
    df_repaired, report = main()
