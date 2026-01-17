"""
Violation Refactor Module
=========================
Triệt để xây dựng lại bộ rules validation với reasoning đúng.

Key Changes:
- Min/Max: Treat as boundary candidates, derive (lower, upper)
- Avg outside: Check against (lower, upper), not raw Min/Max
- Tenure > Age-18: Soft flag only (start_age_lt18)
- TermDeposit < 0: Suspicious flag, not hard error

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ValidationConfig:
    """Validation configuration constants"""
    # Balance prefixes
    BALANCE_PREFIXES: Tuple[str, ...] = ('CurrentAccount', 'TermDeposit', 'Loan')
    
    # Numeric tolerance for floating point comparisons
    RELATIVE_TOLERANCE: float = 1e-6
    
    # Output directory
    OUTPUT_DIR: Path = Path('outputs')


CFG = ValidationConfig()


# =============================================================================
# 1. CLEAN COLUMNS
# =============================================================================

def clean_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, any]]:
    """
    Clean column names: strip whitespace, remove BOM, detect duplicates.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (cleaned DataFrame, cleaning log dict)
    """
    df = df.copy()
    log = {
        'original_columns': df.columns.tolist(),
        'bom_removed': [],
        'whitespace_stripped': [],
        'duplicates_dropped': [],
    }
    
    # Store original columns
    original_cols = df.columns.tolist()
    
    # Clean column names
    new_cols = []
    for i, col in enumerate(original_cols):
        new_col = col
        
        # Remove BOM
        if '\ufeff' in new_col:
            new_col = new_col.replace('\ufeff', '')
            log['bom_removed'].append((col, new_col))
        
        # Strip whitespace
        stripped = new_col.strip()
        if stripped != new_col:
            log['whitespace_stripped'].append((col, stripped))
            new_col = stripped
        
        new_cols.append(new_col)
    
    df.columns = new_cols
    
    # Detect and handle duplicate columns (keep first)
    seen = {}
    final_cols = []
    cols_to_drop = []
    
    for i, col in enumerate(df.columns):
        if col in seen:
            # Duplicate found - mark for dropping
            log['duplicates_dropped'].append({
                'column': col,
                'kept_index': seen[col],
                'dropped_index': i
            })
            cols_to_drop.append(i)
        else:
            seen[col] = i
        final_cols.append(col)
    
    # Drop duplicate columns by position
    if cols_to_drop:
        df = df.iloc[:, [i for i in range(len(df.columns)) if i not in cols_to_drop]]
    
    # Log summary
    if log['bom_removed']:
        logger.info(f"BOM removed from {len(log['bom_removed'])} columns")
    if log['whitespace_stripped']:
        logger.info(f"Whitespace stripped from {len(log['whitespace_stripped'])} columns")
    if log['duplicates_dropped']:
        logger.warning(f"Dropped {len(log['duplicates_dropped'])} duplicate columns (kept first)")
    
    log['cleaned_columns'] = df.columns.tolist()
    
    return df, log


# =============================================================================
# 2. BUILD BALANCE BOUNDS
# =============================================================================

def build_balance_bounds(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Compute lower/upper bounds from Min/Max columns.
    
    CRITICAL REASONING:
    The column NAMES "Min_*_Balance" and "Max_*_Balance" are UNRELIABLE.
    Data entry may have swapped values. We must treat them as two boundary
    candidates and DERIVE the actual lower and upper bounds.
    
    Args:
        df: Input DataFrame
        prefix: One of 'CurrentAccount', 'TermDeposit', 'Loan'
        
    Returns:
        DataFrame with new columns:
        - lower_{prefix}: min(Min_col, Max_col)
        - upper_{prefix}: max(Min_col, Max_col)
        - flag_{prefix}_min_gt_max: 1 if Min > Max (name inconsistency)
    """
    df = df.copy()
    
    min_col = f'Min_{prefix}_Balance'
    max_col = f'Max_{prefix}_Balance'
    
    if min_col not in df.columns or max_col not in df.columns:
        logger.warning(f"Columns {min_col} or {max_col} not found, skipping")
        return df
    
    # Compute true lower and upper bounds
    df[f'lower_{prefix}'] = np.minimum(df[min_col], df[max_col])
    df[f'upper_{prefix}'] = np.maximum(df[min_col], df[max_col])
    
    # Flag where Min > Max (name inconsistency, NOT a pipeline-breaking error)
    df[f'flag_{prefix}_min_gt_max'] = (df[min_col] > df[max_col]).astype(int)
    
    count = df[f'flag_{prefix}_min_gt_max'].sum()
    pct = count / len(df) * 100
    logger.info(f"{prefix}: {count} rows ({pct:.2f}%) have Min > Max (name inconsistency)")
    
    return df


# =============================================================================
# 3. AVG OUTSIDE BOUNDS
# =============================================================================

def avg_outside_bounds(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Check if Avg is outside [lower, upper] bounds with numeric tolerance.
    
    CRITICAL: Uses computed lower/upper, NOT raw Min/Max columns.
    This ensures correct validation even when Min/Max were swapped.
    
    For CurrentAccount: Split into mild vs extreme based on r1/r2 ratios.
    For TermDeposit & Loan: Keep simple flag + clip.
    
    Args:
        df: DataFrame with lower_{prefix} and upper_{prefix} columns
        prefix: One of 'CurrentAccount', 'TermDeposit', 'Loan'
        
    Returns:
        DataFrame with new columns (depends on prefix)
    """
    df = df.copy()
    
    avg_col = f'Avg_{prefix}_Balance'
    lower_col = f'lower_{prefix}'
    upper_col = f'upper_{prefix}'
    
    if avg_col not in df.columns:
        logger.warning(f"Column {avg_col} not found, skipping")
        return df
    
    if lower_col not in df.columns or upper_col not in df.columns:
        logger.warning(f"Bounds for {prefix} not computed, run build_balance_bounds first")
        return df
    
    # Compute numeric tolerance
    tol = CFG.RELATIVE_TOLERANCE * (df[lower_col].abs() + df[upper_col].abs() + 1)
    
    avg = df[avg_col]
    lower = df[lower_col]
    upper = df[upper_col]
    
    # Flag Avg outside bounds
    outside_mask = (avg < lower - tol) | (avg > upper + tol)
    
    if prefix == 'CurrentAccount':
        # ─────────────────────────────────────────────────────────────
        # CurrentAccount: Split into mild vs extreme
        # ─────────────────────────────────────────────────────────────
        eps = 1e-9
        
        # r1 = Avg / upper (scale indicator)
        r1 = avg / (upper.replace(0, np.nan) + eps)
        r1 = r1.fillna(0)
        
        # r2 = (Avg - lower) / (upper - lower) (position indicator)
        range_width = upper - lower + eps
        r2 = (avg - lower) / range_width
        
        # Mild: |r2| <= 2 AND r1 in [0, 2]
        mild_mask = outside_mask & (r2.abs() <= 2) & (r1 >= 0) & (r1 <= 2)
        
        # Extreme: outside AND NOT mild
        extreme_mask = outside_mask & ~mild_mask
        
        df[f'flag_{prefix}_avg_outside_mild'] = mild_mask.astype(int)
        df[f'flag_{prefix}_avg_outside_extreme'] = extreme_mask.astype(int)
        
        # Also keep the combined flag for backward compatibility
        df[f'flag_{prefix}_avg_outside'] = outside_mask.astype(int)
        
        # Store r1, r2 for debugging
        df[f'r1_{prefix}'] = r1
        df[f'r2_{prefix}'] = r2
        
        # Repair logic: clip ONLY for mild, keep original for extreme
        avg2 = avg.copy()
        avg2 = np.where(mild_mask, avg.clip(lower=lower, upper=upper), avg2)
        # For extreme cases, keep original (no clipping)
        df[f'Avg2_{prefix}'] = avg2
        
        mild_count = df[f'flag_{prefix}_avg_outside_mild'].sum()
        extreme_count = df[f'flag_{prefix}_avg_outside_extreme'].sum()
        total_count = outside_mask.sum()
        
        logger.info(f"{prefix}: {total_count} rows ({total_count/len(df)*100:.2f}%) have Avg outside bounds")
        logger.info(f"  → Mild (repairable): {mild_count} ({mild_count/len(df)*100:.2f}%)")
        logger.info(f"  → Extreme (semantics mismatch): {extreme_count} ({extreme_count/len(df)*100:.2f}%)")
        
    else:
        # ─────────────────────────────────────────────────────────────
        # TermDeposit & Loan: Simple flag + clip
        # ─────────────────────────────────────────────────────────────
        df[f'flag_{prefix}_avg_outside'] = outside_mask.astype(int)
        df[f'Avg2_{prefix}'] = avg.clip(lower=lower, upper=upper)
        
        count = outside_mask.sum()
        logger.info(f"{prefix}: {count} rows ({count/len(df)*100:.2f}%) have Avg outside [lower, upper]")
    
    return df


# =============================================================================
# 4. TENURE RULES
# =============================================================================

def detect_tenure_unit(df: pd.DataFrame, threshold: float = 0.05) -> str:
    """
    Auto-detect whether Tenure is in months or years.
    
    Logic:
    - If Tenure is in MONTHS: Tenure_years = Tenure / 12
    - If Tenure is in YEARS: Tenure_years = Tenure
    
    Decision:
    - If treating Tenure as MONTHS reduces start_age<0 rate to < threshold%, use MONTHS
    - Otherwise, use YEARS
    
    Args:
        df: DataFrame with Age and Tenure columns
        threshold: Maximum acceptable rate (%) of start_age < 0 for months hypothesis
        
    Returns:
        'months' or 'years'
    """
    if 'Age' not in df.columns or 'Tenure' not in df.columns:
        return 'years'  # Default
    
    # H1: Years
    start_age_h1 = df['Age'] - df['Tenure']
    rate_neg_h1 = (start_age_h1 < 0).mean() * 100
    
    # H2: Months
    tenure_years_h2 = df['Tenure'] / 12
    start_age_h2 = df['Age'] - tenure_years_h2
    rate_neg_h2 = (start_age_h2 < 0).mean() * 100
    
    # Decision
    if rate_neg_h2 < threshold and rate_neg_h1 > threshold:
        return 'months'
    else:
        return 'years'


def tenure_rules(df: pd.DataFrame, unit: str = 'months') -> pd.DataFrame:
    """
    Apply tenure validation rules.
    
    CONFIRMED: Tenure is in MONTHS based on diagnosis.
    - H2 (months) gives 0% impossible cases
    - H1 (years) gives 1.92% impossible cases
    
    Args:
        df: Input DataFrame with Age and Tenure columns
        unit: 'months' (default), 'years', or 'auto'
            - 'months': Tenure is in months (RECOMMENDED for this dataset)
            - 'years': Tenure is already in years
            - 'auto': Auto-detect based on start_age<0 rate
        
    Returns:
        DataFrame with new columns:
        - Tenure_years: Tenure / 12 (when unit='months')
        - start_age_years: Age - Tenure_years
        - flag_tenure_gt_age: HARD flag, 1 if Tenure_years > Age (impossible)
        - flag_start_age_lt18: SOFT flag, 1 if start_age_years < 18
        - flag_tenure_unit_assumed_months: Always 1 (for transparency)
    """
    df = df.copy()
    
    if 'Age' not in df.columns or 'Tenure' not in df.columns:
        logger.warning("Age or Tenure column not found, skipping tenure rules")
        return df
    
    # Detect or use specified unit
    if unit == 'auto':
        detected_unit = detect_tenure_unit(df)
        logger.info(f"Tenure unit auto-detected as: {detected_unit.upper()}")
    else:
        detected_unit = unit
    
    # Convert Tenure to years
    if detected_unit == 'months':
        df['Tenure_years'] = df['Tenure'] / 12.0
        df['flag_tenure_unit_assumed_months'] = 1
        logger.info("Tenure converted: Tenure_years = Tenure / 12")
    else:
        df['Tenure_years'] = df['Tenure']
        df['flag_tenure_unit_assumed_months'] = 0
    
    # Compute start_age_years (using Tenure_years)
    df['start_age_years'] = df['Age'] - df['Tenure_years']
    
    # Also keep 'start_age' for backward compatibility (same as start_age_years)
    df['start_age'] = df['start_age_years']
    
    # HARD flag: Tenure_years > Age (with tiny tolerance for floating point)
    # This is mathematically impossible - you can't be a customer longer than you've been alive
    df['flag_tenure_gt_age'] = (df['Tenure_years'] > df['Age'] + 1e-6).astype(int)
    
    # SOFT flag: start_age_years < 18 (unusual but NOT impossible)
    # Youth savings accounts, parents opening accounts, etc.
    df['flag_start_age_lt18'] = (df['start_age_years'] < 18).astype(int)
    
    hard_count = df['flag_tenure_gt_age'].sum()
    soft_count = df['flag_start_age_lt18'].sum()
    neg_count = (df['start_age_years'] < 0).sum()
    
    logger.info(f"Tenure: {hard_count} rows ({hard_count/len(df)*100:.2f}%) have Tenure_years > Age (HARD)")
    logger.info(f"Tenure: {soft_count} rows ({soft_count/len(df)*100:.2f}%) have start_age_years < 18 (SOFT)")
    logger.info(f"Tenure: {neg_count} rows ({neg_count/len(df)*100:.2f}%) have start_age_years < 0")
    
    return df


# =============================================================================
# 5. TERM DEPOSIT NEGATIVE RULES
# =============================================================================

def termdeposit_negative_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle negative TermDeposit balances.
    
    CRITICAL: Negative term deposits are SUSPICIOUS, not hard errors.
    We flag them but do NOT drop rows or set to zero.
    Instead, we create robust signed_log features.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with new columns:
        - flag_termdeposit_negative_any: 1 if any TD balance < 0
        - slog_Min_TermDeposit: sign(x) * log1p(|x|)
        - slog_Avg_TermDeposit: sign(x) * log1p(|x|)
        - slog_Max_TermDeposit: sign(x) * log1p(|x|)
    """
    df = df.copy()
    
    td_cols = [
        'Min_TermDeposit_Balance',
        'Avg_TermDeposit_Balance',
        'Max_TermDeposit_Balance'
    ]
    
    # Check columns exist
    existing_cols = [c for c in td_cols if c in df.columns]
    if not existing_cols:
        logger.warning("No TermDeposit columns found, skipping")
        return df
    
    # Flag any negative
    negative_mask = (df[existing_cols] < 0).any(axis=1)
    df['flag_termdeposit_negative_any'] = negative_mask.astype(int)
    
    count = df['flag_termdeposit_negative_any'].sum()
    pct = count / len(df) * 100
    logger.info(f"TermDeposit: {count} rows ({pct:.2f}%) have any negative value (SUSPICIOUS)")
    
    # Create signed_log features (robust to negatives)
    for col in existing_cols:
        slog_name = f"slog_{col.replace('_Balance', '').replace('_', '')}"
        # signed_log: sign(x) * log1p(|x|)
        df[slog_name] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
    
    logger.info(f"Created {len(existing_cols)} signed_log features for TermDeposit")
    
    return df


# =============================================================================
# 6. GENERATE NEW VIOLATION REPORT
# =============================================================================

def generate_new_violation_report(
    df: pd.DataFrame, 
    output_path: Optional[Path] = None
) -> Dict:
    """
    Generate a comprehensive violation report with proper categorization.
    
    Categories:
    - HARD inconsistencies: min_gt_max (all), avg_outside (TD/Loan), CA_avg_outside_mild, tenure_gt_age
    - SOFT flags: start_age_lt18
    - SUSPICIOUS flags: termdeposit_negative, CurrentAccount_avg_outside_extreme
    
    Args:
        df: DataFrame with all flags computed
        output_path: Path to save markdown report
        
    Returns:
        Dict with violation counts and overlaps
    """
    if output_path is None:
        output_path = CFG.OUTPUT_DIR / 'violation_refactor_report.md'
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Define flag categories explicitly
    hard_flags = []
    soft_flags = []
    suspicious_flags = []
    
    # Categorize flags properly
    for col in df.columns:
        if col.startswith('flag_'):
            # HARD flags
            if 'min_gt_max' in col:
                hard_flags.append(col)
            elif 'TermDeposit_avg_outside' in col or 'Loan_avg_outside' in col:
                hard_flags.append(col)
            elif 'CurrentAccount_avg_outside_mild' in col:
                hard_flags.append(col)
            elif 'tenure_gt_age' in col:
                hard_flags.append(col)
            # SOFT flags
            elif 'start_age_lt18' in col:
                soft_flags.append(col)
            # SUSPICIOUS flags
            elif 'CurrentAccount_avg_outside_extreme' in col:
                suspicious_flags.append(col)
            elif 'negative' in col:
                suspicious_flags.append(col)
    
    # Count violations
    counts = {}
    for flag in hard_flags + soft_flags + suspicious_flags:
        if flag in df.columns:
            counts[flag] = df[flag].sum()
    
    # Compute overlaps for hard flags
    overlaps = {}
    for i, f1 in enumerate(hard_flags):
        for f2 in hard_flags[i+1:]:
            if f1 in df.columns and f2 in df.columns:
                overlap = ((df[f1] == 1) & (df[f2] == 1)).sum()
                if overlap > 0:
                    overlaps[f'{f1} AND {f2}'] = overlap
    
    # Summary stats
    n_rows = len(df)
    hard_any = (df[hard_flags].sum(axis=1) > 0).sum() if hard_flags else 0
    soft_any = (df[soft_flags].sum(axis=1) > 0).sum() if soft_flags else 0
    suspicious_any = (df[suspicious_flags].sum(axis=1) > 0).sum() if suspicious_flags else 0
    
    # Generate report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# Violation Refactor Report\n\n")
        f.write(f"**Generated:** 2026-01-17\n\n")
        f.write(f"**Dataset:** {n_rows:,} rows\n\n")
        
        f.write("## Executive Summary\n\n")
        f.write("### Validation Philosophy Change\n\n")
        f.write("This report uses **REFACTORED** validation rules with proper reasoning:\n\n")
        f.write("| Old Rule | Problem | New Approach |\n")
        f.write("|----------|---------|-------------|\n")
        f.write("| `Min > Max` = Hard Error | Relies on column NAMES | Treat as boundary candidates, derive `(lower, upper)` |\n")
        f.write("| `Tenure > Age-18` = Hard Error | Overly strict | SOFT flag only (youth accounts possible) |\n")
        f.write("| `TermDeposit < 0` = Error | Could be valid | SUSPICIOUS flag + robust signed_log features |\n")
        f.write("| `Avg outside [Min,Max]` | Checked against raw | Check against `(lower, upper)` after derivation |\n\n")
        
        f.write("### Why Min/Max Names Are Unreliable\n\n")
        f.write("The column names `Min_*_Balance` and `Max_*_Balance` **do not guarantee** that:\n")
        f.write("- `Min_*_Balance` ≤ `Max_*_Balance`\n\n")
        f.write("This could be due to:\n")
        f.write("1. Data entry error (columns were swapped)\n")
        f.write("2. ETL bug (wrong column mapping)\n")
        f.write("3. Temporal semantics (Min was computed differently)\n\n")
        f.write("**Solution:** Treat them as **two boundary candidates** and derive:\n")
        f.write("```\n")
        f.write("lower = min(Min_col, Max_col)\n")
        f.write("upper = max(Min_col, Max_col)\n")
        f.write("```\n")
        f.write("Then `flag_min_gt_max` becomes an **inconsistency indicator**, not a pipeline-breaking error.\n\n")
        
        f.write("## Violation Counts\n\n")
        
        f.write("### HARD Inconsistencies (Data Quality Issues)\n\n")
        f.write("| Flag | Count | % | Description |\n")
        f.write("|------|-------|---|-------------|\n")
        for flag in hard_flags:
            if flag in counts:
                pct = counts[flag] / n_rows * 100
                desc = "Name inconsistency" if 'min_gt_max' in flag else "Value outside derived bounds" if 'avg_outside' in flag else "Mathematical impossibility"
                f.write(f"| `{flag}` | {counts[flag]:,} | {pct:.2f}% | {desc} |\n")
        f.write(f"\n**Total rows with ANY hard flag:** {hard_any:,} ({hard_any/n_rows*100:.2f}%)\n\n")
        
        f.write("### SOFT Flags (Unusual but Possible)\n\n")
        f.write("| Flag | Count | % | Description |\n")
        f.write("|------|-------|---|-------------|\n")
        for flag in soft_flags:
            if flag in counts:
                pct = counts[flag] / n_rows * 100
                f.write(f"| `{flag}` | {counts[flag]:,} | {pct:.2f}% | Customer started before age 18 |\n")
        f.write(f"\n**Total rows with ANY soft flag:** {soft_any:,} ({soft_any/n_rows*100:.2f}%)\n\n")
        
        f.write("### SUSPICIOUS Flags (Needs Investigation)\n\n")
        f.write("| Flag | Count | % | Description |\n")
        f.write("|------|-------|---|-------------|\n")
        for flag in suspicious_flags:
            if flag in counts:
                pct = counts[flag] / n_rows * 100
                f.write(f"| `{flag}` | {counts[flag]:,} | {pct:.2f}% | Term deposits should be non-negative |\n")
        f.write(f"\n**Total rows with ANY suspicious flag:** {suspicious_any:,} ({suspicious_any/n_rows*100:.2f}%)\n\n")
        
        f.write("## Overlap Analysis (Hard Flags)\n\n")
        if overlaps:
            f.write("| Flag Pair | Overlap Count | % of Dataset |\n")
            f.write("|-----------|---------------|---------------|\n")
            for pair, count in sorted(overlaps.items(), key=lambda x: -x[1]):
                pct = count / n_rows * 100
                f.write(f"| {pair} | {count:,} | {pct:.2f}% |\n")
        else:
            f.write("No significant overlaps detected.\n")
        
        f.write("\n## Conclusion\n\n")
        f.write("After refactoring:\n\n")
        f.write("1. **No more explosion** due to `Min > Max` — we derive bounds correctly\n")
        f.write("2. **`Tenure > Age-18`** is now SOFT — ~34% of data is no longer flagged as error\n")
        f.write("3. **Negative TermDeposit** is SUSPICIOUS with robust features — no data loss\n")
        f.write("4. **`Avg outside bounds`** is checked against DERIVED bounds — accurate detection\n\n")
        f.write("---\n")
        f.write("*Report generated by violation_refactor.py*\n")
    
    logger.info(f"Report saved to: {output_path}")
    
    return {
        'counts': counts,
        'overlaps': overlaps,
        'summary': {
            'n_rows': n_rows,
            'hard_any': hard_any,
            'soft_any': soft_any,
            'suspicious_any': suspicious_any,
        }
    }


# =============================================================================
# FULL PIPELINE
# =============================================================================

def apply_all_rules(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply all validation rules to a DataFrame.
    
    Args:
        df: Input DataFrame (train or test)
        
    Returns:
        Tuple of (processed DataFrame, validation report dict)
    """
    logger.info("=" * 60)
    logger.info("STARTING VIOLATION REFACTOR PIPELINE")
    logger.info("=" * 60)
    
    # 1. Clean columns
    df, clean_log = clean_columns(df)
    
    # 2. Build balance bounds for each prefix
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
    
    # 3. Check Avg outside bounds
    for prefix in CFG.BALANCE_PREFIXES:
        df = avg_outside_bounds(df, prefix)
    
    # 4. Tenure rules
    df = tenure_rules(df)
    
    # 5. TermDeposit negative rules
    df = termdeposit_negative_rules(df)
    
    # 6. Generate report
    report = generate_new_violation_report(df)
    report['clean_log'] = clean_log
    
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    
    return df, report


# =============================================================================
# EXPORT UTILITIES
# =============================================================================

def export_violation_counts(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Export violation counts to CSV with proper categorization"""
    flag_cols = [c for c in df.columns if c.startswith('flag_')]
    
    counts = []
    for col in flag_cols:
        count = df[col].sum()
        pct = count / len(df) * 100
        
        # Categorize with new logic
        if 'min_gt_max' in col:
            category = 'HARD'
        elif 'TermDeposit_avg_outside' in col or 'Loan_avg_outside' in col:
            category = 'HARD'
        elif 'CurrentAccount_avg_outside_mild' in col:
            category = 'HARD'
        elif 'tenure_gt_age' in col:
            category = 'HARD'
        elif 'start_age_lt18' in col:
            category = 'SOFT'
        elif 'CurrentAccount_avg_outside_extreme' in col:
            category = 'SUSPICIOUS'
        elif 'negative' in col:
            category = 'SUSPICIOUS'
        elif 'tenure_unit' in col:
            category = 'INFO'
        else:
            category = 'OTHER'
        
        counts.append({
            'flag': col,
            'category': category,
            'count': count,
            'pct': pct,
        })
    
    counts_df = pd.DataFrame(counts)
    counts_df = counts_df.sort_values(['category', 'count'], ascending=[True, False])
    counts_df.to_csv(output_path, index=False)
    
    logger.info(f"Violation counts saved to: {output_path}")
    
    return counts_df
