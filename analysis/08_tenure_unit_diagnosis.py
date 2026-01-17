"""
Tenure Unit Diagnosis
======================
Diagnose whether Tenure is in YEARS or MONTHS.

Hypothesis:
- H1: Tenure is in years (Tenure_years = Tenure)
- H2: Tenure is in months (Tenure_years = Tenure / 12)

Author: Data Science Team
Date: 2026-01-17
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent.parent


def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main() -> None:
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " TENURE UNIT DIAGNOSIS ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Load data
    data_path = ROOT / 'data' / 'train.csv'
    df = pd.read_csv(data_path)
    n_rows = len(df)
    
    print(f"\n    Loaded: {n_rows:,} rows")
    
    # ─────────────────────────────────────────────────────────────────
    # 1) Descriptive stats
    # ─────────────────────────────────────────────────────────────────
    print_header("1) DESCRIPTIVE STATISTICS")
    
    print("\n    Age:")
    print(df['Age'].describe().to_string())
    
    print("\n    Tenure:")
    print(df['Tenure'].describe().to_string())
    
    # Key ratios
    print("\n    Key observations:")
    print(f"      Age mean:    {df['Age'].mean():>8.2f}")
    print(f"      Age max:     {df['Age'].max():>8.2f}")
    print(f"      Tenure mean: {df['Tenure'].mean():>8.2f}")
    print(f"      Tenure max:  {df['Tenure'].max():>8.2f}")
    print(f"      Tenure/Age ratio (mean): {df['Tenure'].mean() / df['Age'].mean():>8.4f}")
    
    # ─────────────────────────────────────────────────────────────────
    # 2) Hypothesis comparison
    # ─────────────────────────────────────────────────────────────────
    print_header("2) HYPOTHESIS COMPARISON")
    
    results = []
    
    for hypothesis, divisor in [("H1: Tenure in YEARS", 1), ("H2: Tenure in MONTHS", 12)]:
        tenure_years = df['Tenure'] / divisor
        start_age = df['Age'] - tenure_years
        
        # Calculate rates
        rate_tenure_gt_age = (tenure_years > df['Age'] + 1e-6).mean() * 100
        rate_start_age_neg = (start_age < 0).mean() * 100
        rate_start_age_lt18 = (start_age < 18).mean() * 100
        
        results.append({
            'hypothesis': hypothesis,
            'divisor': divisor,
            'rate_tenure_gt_age_%': rate_tenure_gt_age,
            'rate_start_age_neg_%': rate_start_age_neg,
            'rate_start_age_lt18_%': rate_start_age_lt18,
            'tenure_years_mean': tenure_years.mean(),
            'tenure_years_max': tenure_years.max(),
            'start_age_mean': start_age.mean(),
            'start_age_min': start_age.min(),
        })
        
        print(f"\n    {hypothesis}")
        print(f"      Tenure_years mean:           {tenure_years.mean():>8.2f}")
        print(f"      Tenure_years max:            {tenure_years.max():>8.2f}")
        print(f"      start_age mean:              {start_age.mean():>8.2f}")
        print(f"      start_age min:               {start_age.min():>8.2f}")
        print()
        print(f"      rate(Tenure_years > Age):    {rate_tenure_gt_age:>8.4f}%")
        print(f"      rate(start_age < 0):         {rate_start_age_neg:>8.4f}%")
        print(f"      rate(start_age < 18):        {rate_start_age_lt18:>8.4f}%")
    
    # Comparison table
    print("\n    " + "─" * 60)
    print("    COMPARISON TABLE")
    print("    " + "─" * 60)
    
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.set_index('hypothesis')
    print(comparison_df[['rate_tenure_gt_age_%', 'rate_start_age_neg_%', 'rate_start_age_lt18_%']].to_string())
    
    # ─────────────────────────────────────────────────────────────────
    # 3) Auto decision
    # ─────────────────────────────────────────────────────────────────
    print_header("3) AUTO DECISION")
    
    h1_neg_rate = results[0]['rate_start_age_neg_%']
    h2_neg_rate = results[1]['rate_start_age_neg_%']
    
    # Decision: if H2 makes start_age<0 rate drop significantly (< 0.05%)
    threshold = 0.05
    
    print(f"    H1 start_age < 0 rate: {h1_neg_rate:.4f}%")
    print(f"    H2 start_age < 0 rate: {h2_neg_rate:.4f}%")
    print(f"    Threshold for accepting H2: < {threshold}%")
    print()
    
    if h2_neg_rate < threshold:
        decision = "H2: Tenure is in MONTHS"
        unit = "months"
        print(f"    ✅ DECISION: {decision}")
        print(f"       H2 reduces impossible cases from {h1_neg_rate:.4f}% to {h2_neg_rate:.4f}%")
        print(f"       → Tenure should be divided by 12 to get years")
    else:
        decision = "H1: Tenure is in YEARS"
        unit = "years"
        print(f"    ⚠️  DECISION: {decision}")
        print(f"       H2 does not sufficiently reduce impossible cases")
    
    # Additional evidence
    print()
    print("    Additional evidence:")
    print(f"      If H1 (years): Tenure max = {results[0]['tenure_years_max']:.2f} years")
    print(f"        → Customer opened account at age {results[0]['start_age_min']:.2f} (IMPOSSIBLE)")
    print(f"      If H2 (months): Tenure max = {results[1]['tenure_years_max']:.2f} years")
    print(f"        → Customer opened account at age {results[1]['start_age_min']:.2f} (PLAUSIBLE)")
    
    # ─────────────────────────────────────────────────────────────────
    # Export results
    # ─────────────────────────────────────────────────────────────────
    print_header("4) EXPORT")
    
    output_dir = ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    
    export_df = pd.DataFrame(results)
    export_df['decision'] = ''
    export_df.loc[export_df['hypothesis'].str.contains('MONTHS' if unit == 'months' else 'YEARS'), 'decision'] = 'SELECTED'
    
    export_path = output_dir / 'tenure_unit_comparison.csv'
    export_df.to_csv(export_path, index=False)
    print(f"    ✓ Exported: {export_path}")
    
    # ─────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " CONCLUSION ".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  Tenure unit: {unit.upper():53s} ║")
    print(f"║  Conversion: Tenure_years = Tenure / {12 if unit == 'months' else 1:38d} ║")
    print("╚" + "═" * 68 + "╝")


if __name__ == "__main__":
    main()
