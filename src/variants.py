"""
Variant Pipelines for Datastorm 2025
=====================================
Defines different data processing strategies based on A/B test results.

WINNER: A_no_clip (no clipping, only flags)

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.validation.violation_refactor import (
    clean_columns, build_balance_bounds, tenure_rules, 
    termdeposit_negative_rules, CFG
)


# =============================================================================
# VARIANT A: NO CLIP (WINNER)
# =============================================================================

def apply_a_no_clip(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply Variant A: No Clipping pipeline.
    
    This is the WINNER from A/B testing.
    
    Steps:
    1. clean_columns - remove BOM, strip whitespace, handle duplicates
    2. build_balance_bounds - compute lower/upper, flag min_gt_max
    3. Set Avg2 = Avg (NO CLIPPING)
    4. Compute avg_outside flags (but don't clip)
    5. tenure_rules - Tenure_years = Tenure/12, start_age_years, flags
    6. termdeposit_negative_rules - flag negatives, create signed_log features
    
    Args:
        df: Input DataFrame (train or test)
        
    Returns:
        Tuple of (processed DataFrame, processing log dict)
    """
    logger.info("=" * 60)
    logger.info("VARIANT A: NO CLIP PIPELINE")
    logger.info("=" * 60)
    
    df = df.copy()
    log = {'variant': 'A_no_clip', 'steps': []}
    
    # Step 1: Clean columns
    df, clean_log = clean_columns(df)
    log['steps'].append({'step': 'clean_columns', 'log': clean_log})
    
    # Step 2 & 3: Build bounds + set Avg2 = Avg (no clip)
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
        
        avg_col = f'Avg_{prefix}_Balance'
        if avg_col in df.columns:
            # NO CLIPPING: Avg2 = Avg
            df[f'Avg2_{prefix}'] = df[avg_col]
            
            # Still compute flag for avg_outside (useful as feature)
            lower = df[f'lower_{prefix}']
            upper = df[f'upper_{prefix}']
            tol = 1e-6 * (lower.abs() + upper.abs() + 1)
            
            outside_mask = (df[avg_col] < lower - tol) | (df[avg_col] > upper + tol)
            df[f'flag_{prefix}_avg_outside'] = outside_mask.astype(int)
            
            count = outside_mask.sum()
            pct = count / len(df) * 100
            logger.info(f"{prefix}: {count} rows ({pct:.2f}%) have Avg outside bounds (NOT clipped)")
    
    log['steps'].append({'step': 'build_bounds_no_clip', 'prefixes': list(CFG.BALANCE_PREFIXES)})
    
    # Step 4: Tenure rules
    df = tenure_rules(df, unit='months')
    log['steps'].append({'step': 'tenure_rules', 'unit': 'months'})
    
    # Step 5: TermDeposit negative rules
    df = termdeposit_negative_rules(df)
    log['steps'].append({'step': 'termdeposit_negative_rules'})
    
    # Summary
    n_flags = len([c for c in df.columns if c.startswith('flag_')])
    logger.info(f"Created {n_flags} flag columns")
    logger.info("=" * 60)
    logger.info("VARIANT A COMPLETE (NO CLIPPING)")
    logger.info("=" * 60)
    
    log['n_flags'] = n_flags
    log['output_shape'] = df.shape
    
    return df, log


# =============================================================================
# VARIANT B: CLIP ALL (for comparison)
# =============================================================================

def apply_b_clip_all(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply Variant B: Clip All pipeline.
    Clips Avg to [lower, upper] for all balance types.
    """
    logger.info("VARIANT B: CLIP ALL PIPELINE")
    
    df = df.copy()
    log = {'variant': 'B_clip_all', 'steps': []}
    
    df, clean_log = clean_columns(df)
    
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
        
        avg_col = f'Avg_{prefix}_Balance'
        if avg_col in df.columns:
            lower = df[f'lower_{prefix}']
            upper = df[f'upper_{prefix}']
            tol = 1e-6 * (lower.abs() + upper.abs() + 1)
            
            # CLIP ALL
            df[f'Avg2_{prefix}'] = df[avg_col].clip(lower=lower, upper=upper)
            df[f'flag_{prefix}_avg_outside'] = ((df[avg_col] < lower - tol) | (df[avg_col] > upper + tol)).astype(int)
    
    df = tenure_rules(df, unit='months')
    df = termdeposit_negative_rules(df)
    
    log['output_shape'] = df.shape
    return df, log


# =============================================================================
# VARIANT C: CURRENT BEST (CA mild-only clip)
# =============================================================================

def apply_c_current_best(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply Variant C: Current Best pipeline.
    CA mild-only clip, TD/Loan full clip.
    """
    from src.validation.violation_refactor import apply_all_rules
    return apply_all_rules(df)


# =============================================================================
# VARIANT REGISTRY
# =============================================================================

VARIANTS = {
    'A_no_clip': apply_a_no_clip,
    'B_clip_all': apply_b_clip_all,
    'C_current_best': apply_c_current_best,
}


def get_variant(name: str):
    """Get variant function by name."""
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant: {name}. Available: {list(VARIANTS.keys())}")
    return VARIANTS[name]


def list_variants():
    """List available variants."""
    return list(VARIANTS.keys())
