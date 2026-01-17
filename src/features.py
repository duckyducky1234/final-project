"""
Feature Engineering Module
===========================
Creates all features for Datastorm 2025 pipeline.
Uses violation_refactor outputs + additional engineering.

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def signed_log1p(x: pd.Series) -> pd.Series:
    """Signed log1p: sign(x) * log1p(|x|) - robust to negatives"""
    return np.sign(x) * np.log1p(np.abs(x))


def safe_divide(a: pd.Series, b: pd.Series, fill: float = 0.0) -> pd.Series:
    """Safe division with eps to avoid division by zero"""
    eps = 1e-9
    return a / (b + eps)


# =============================================================================
# MAIN FEATURE ENGINEERING FUNCTION
# =============================================================================

def make_features(
    df: pd.DataFrame,
    balance_prefixes: List[str] = ['CurrentAccount', 'TermDeposit', 'Loan'],
    target_col: str = 'Avg_Trans_Amount',
    is_train: bool = True
) -> pd.DataFrame:
    """
    Create all features from a DataFrame that has already been processed
    by violation_refactor (lower/upper/Avg2/flags already exist).
    
    Args:
        df: DataFrame with violation_refactor outputs
        balance_prefixes: List of balance prefixes
        target_col: Name of target column (excluded from features)
        is_train: Whether this is training data
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    n_original = len(df.columns)
    
    logger.info(f"Starting feature engineering on {len(df)} rows, {n_original} columns")
    
    # =========================================================================
    # A) BALANCE FEATURES FOR EACH PREFIX
    # =========================================================================
    for prefix in balance_prefixes:
        logger.info(f"  Engineering features for {prefix}...")
        
        lower_col = f'lower_{prefix}'
        upper_col = f'upper_{prefix}'
        avg_col = f'Avg_{prefix}_Balance'
        
        # Skip if columns don't exist
        if lower_col not in df.columns:
            continue
        
        # Select correct Avg2 column (already computed by violation_refactor)
        avg2_col = f'Avg2_{prefix}'
        if avg2_col not in df.columns:
            # Fallback: use original Avg
            df[avg2_col] = df[avg_col]
        
        lower = df[lower_col]
        upper = df[upper_col]
        avg2 = df[avg2_col]
        
        # Range and midpoint
        df[f'range_{prefix}'] = upper - lower
        df[f'mid_{prefix}'] = (lower + upper) / 2
        
        # Position features
        df[f'avg2_minus_mid_{prefix}'] = avg2 - df[f'mid_{prefix}']
        df[f'avg2_minus_lower_{prefix}'] = avg2 - lower
        df[f'upper_minus_avg2_{prefix}'] = upper - avg2
        
        # Skew: (upper - avg2) / (avg2 - lower + eps)
        eps = 1e-9
        df[f'skew_{prefix}'] = safe_divide(upper - avg2, avg2 - lower + eps)
        
        # Signed log transforms for robustness
        for col in [lower_col, upper_col, avg2_col, avg_col]:
            if col in df.columns:
                slog_name = f'slog_{col}'
                df[slog_name] = signed_log1p(df[col])
        
        # Range log
        df[f'slog_range_{prefix}'] = signed_log1p(df[f'range_{prefix}'])
        
        # Is negative flags
        df[f'is_neg_lower_{prefix}'] = (lower < 0).astype(int)
        df[f'is_neg_upper_{prefix}'] = (upper < 0).astype(int)
        df[f'is_neg_avg2_{prefix}'] = (avg2 < 0).astype(int)
        
        # Count features (if No_* column exists)
        count_col = f'No_{prefix}'
        if count_col in df.columns:
            # Interaction: balance per account
            df[f'avg2_per_count_{prefix}'] = safe_divide(avg2, df[count_col])
            df[f'has_{prefix}'] = (df[count_col] > 0).astype(int)
    
    # =========================================================================
    # B) CROSS-PRODUCT TOTALS
    # =========================================================================
    logger.info("  Engineering cross-product totals...")
    
    # Total upper across all balance types
    upper_cols = [f'upper_{p}' for p in balance_prefixes if f'upper_{p}' in df.columns]
    if upper_cols:
        df['total_upper'] = df[upper_cols].sum(axis=1)
        df['slog_total_upper'] = signed_log1p(df['total_upper'])
    
    # Total avg2 across all balance types
    avg2_cols = [f'Avg2_{p}' for p in balance_prefixes if f'Avg2_{p}' in df.columns]
    if avg2_cols:
        df['total_avg2'] = df[avg2_cols].sum(axis=1)
        df['slog_total_avg2'] = signed_log1p(df['total_avg2'])
        
        # Ratios: each avg2 / total_avg2
        for p in balance_prefixes:
            avg2_col = f'Avg2_{p}'
            if avg2_col in df.columns:
                df[f'ratio_avg2_{p}'] = safe_divide(df[avg2_col], df['total_avg2'])
    
    # Total lower
    lower_cols = [f'lower_{p}' for p in balance_prefixes if f'lower_{p}' in df.columns]
    if lower_cols:
        df['total_lower'] = df[lower_cols].sum(axis=1)
        df['slog_total_lower'] = signed_log1p(df['total_lower'])
    
    # Total range
    range_cols = [f'range_{p}' for p in balance_prefixes if f'range_{p}' in df.columns]
    if range_cols:
        df['total_range'] = df[range_cols].sum(axis=1)
        df['slog_total_range'] = signed_log1p(df['total_range'])
    
    # =========================================================================
    # C) AGE / TENURE FEATURES
    # =========================================================================
    logger.info("  Engineering age/tenure features...")
    
    if 'Tenure_years' in df.columns and 'Age' in df.columns:
        eps = 1e-9
        
        # Tenure ratio
        df['tenure_ratio'] = safe_divide(df['Tenure_years'], df['Age'])
        
        # Log transforms
        df['log_age'] = np.log1p(df['Age'])
        df['log_tenure_years'] = np.log1p(df['Tenure_years'].clip(lower=0))
        
        # Start age is already computed by violation_refactor
        if 'start_age_years' in df.columns:
            df['log_start_age_years'] = np.log1p(df['start_age_years'].clip(lower=0))
        
        # Age buckets
        df['age_bucket'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 55, 100], labels=False)
        
        # Tenure buckets (in years)
        df['tenure_bucket'] = pd.cut(df['Tenure_years'], bins=[0, 1, 2, 5, 10, 100], labels=False)
    
    # =========================================================================
    # D) TRANSACTION FEATURES
    # =========================================================================
    logger.info("  Engineering transaction features...")
    
    if 'Avg_Trans_no_month' in df.columns:
        df['log_trans_no_month'] = np.log1p(df['Avg_Trans_no_month'].clip(lower=0))
    
    if 'No_Activity_Name' in df.columns and 'Type_Transactions' in df.columns:
        df['activity_x_type'] = df['No_Activity_Name'] * df['Type_Transactions']
    
    # =========================================================================
    # E) CARD FEATURES
    # =========================================================================
    if 'No_CC' in df.columns and 'No_DC' in df.columns:
        df['total_cards'] = df['No_CC'] + df['No_DC']
        df['has_cc'] = (df['No_CC'] > 0).astype(int)
        df['has_dc'] = (df['No_DC'] > 0).astype(int)
    
    # =========================================================================
    # F) FLAG AGGREGATION
    # =========================================================================
    logger.info("  Aggregating flags...")
    
    # Count total hard flags
    hard_flag_cols = [c for c in df.columns if c.startswith('flag_') and 'min_gt_max' in c]
    if hard_flag_cols:
        df['n_min_gt_max_flags'] = df[hard_flag_cols].sum(axis=1)
    
    # Count avg_outside flags
    avg_outside_cols = [c for c in df.columns if c.startswith('flag_') and 'avg_outside' in c and 'mild' not in c and 'extreme' not in c]
    if avg_outside_cols:
        df['n_avg_outside_flags'] = df[avg_outside_cols].sum(axis=1)
    
    # =========================================================================
    # FINAL CLEANUP
    # =========================================================================
    n_new = len(df.columns) - n_original
    logger.info(f"Feature engineering complete: added {n_new} features, total {len(df.columns)} columns")
    
    return df


# =============================================================================
# DETECT CATEGORICAL COLUMNS
# =============================================================================

def detect_categorical_cols(
    df: pd.DataFrame,
    nunique_threshold: int = 20,
    exclude_cols: List[str] = None
) -> List[str]:
    """
    Detect categorical columns: object dtype + int with low cardinality.
    
    Args:
        df: DataFrame
        nunique_threshold: Max unique values for int columns to be considered categorical
        exclude_cols: Columns to exclude from detection
        
    Returns:
        List of categorical column names
    """
    if exclude_cols is None:
        exclude_cols = []
    
    cat_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        
        if df[col].dtype == 'object':
            cat_cols.append(col)
        elif df[col].dtype in ['int64', 'int32', 'int16', 'int8']:
            if df[col].nunique() <= nunique_threshold:
                cat_cols.append(col)
    
    return cat_cols


# =============================================================================
# GET FEATURE COLUMNS
# =============================================================================

def get_feature_columns(
    df: pd.DataFrame,
    target_col: str = 'Avg_Trans_Amount',
    id_col: str = 'Customer_number',
    drop_cols: List[str] = None
) -> Tuple[List[str], List[str]]:
    """
    Get list of feature columns and categorical columns.
    
    Args:
        df: DataFrame with all features
        target_col: Target column name
        id_col: ID column name
        drop_cols: Additional columns to drop
        
    Returns:
        Tuple of (feature_columns, categorical_columns)
    """
    if drop_cols is None:
        drop_cols = []
    
    # Columns to exclude from features
    exclude = set([target_col, id_col] + drop_cols)
    
    # Also exclude intermediate columns that shouldn't be features
    exclude_patterns = ['_orig', 'r1_', 'r2_']  # Debug columns
    
    feature_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if any(pat in col for pat in exclude_patterns):
            continue
        feature_cols.append(col)
    
    # Get categorical among features
    cat_cols = detect_categorical_cols(df[feature_cols], nunique_threshold=20)
    
    return feature_cols, cat_cols


# =============================================================================
# QUALITY CHECKS
# =============================================================================

def quality_check(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'Avg_Trans_Amount'
) -> None:
    """
    Run quality checks on train/test features.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        feature_cols: List of feature columns
        target_col: Target column name
    """
    logger.info("=" * 60)
    logger.info("QUALITY CHECKS")
    logger.info("=" * 60)
    
    # 1. Check same columns
    train_feat = set(feature_cols)
    test_cols = set(test_df.columns)
    missing_in_test = train_feat - test_cols
    
    if missing_in_test:
        logger.warning(f"Features missing in test: {missing_in_test}")
    else:
        logger.info("✓ All feature columns present in test")
    
    # 2. Check for NaN/Inf in numeric columns
    numeric_cols = [c for c in feature_cols if train_df[c].dtype in ['float64', 'float32', 'int64', 'int32']]
    
    train_nan_count = train_df[numeric_cols].isna().sum().sum()
    train_inf_count = np.isinf(train_df[numeric_cols].select_dtypes(include=[np.number])).sum().sum()
    
    if train_nan_count > 0:
        logger.warning(f"Train NaN count: {train_nan_count}")
        nan_cols = train_df[numeric_cols].isna().sum()
        nan_cols = nan_cols[nan_cols > 0]
        for col, cnt in nan_cols.items():
            logger.warning(f"  {col}: {cnt} NaN ({cnt/len(train_df)*100:.2f}%)")
    else:
        logger.info("✓ No NaN in train numeric features")
    
    if train_inf_count > 0:
        logger.warning(f"Train Inf count: {train_inf_count}")
    else:
        logger.info("✓ No Inf in train numeric features")
    
    # 3. Check target
    if target_col in train_df.columns:
        target = train_df[target_col]
        if target.isna().any():
            logger.warning(f"Target has {target.isna().sum()} NaN values!")
        if (target < 0).any():
            logger.warning(f"Target has {(target < 0).sum()} negative values!")
        else:
            logger.info("✓ Target has no NaN and no negative values")
    
    logger.info("=" * 60)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from src.validation.violation_refactor import apply_all_rules
    from src.config import DATA_CFG, TRAIN_CFG
    
    TRAIN_CFG.ensure_dirs()
    
    # Load data
    logger.info("Loading train data...")
    train_df = pd.read_csv(DATA_CFG.train_path)
    logger.info(f"Train shape: {train_df.shape}")
    
    logger.info("Loading test data...")
    test_df = pd.read_csv(DATA_CFG.test_path)
    logger.info(f"Test shape: {test_df.shape}")
    
    # Apply violation refactor
    logger.info("Applying violation refactor to train...")
    train_df, _ = apply_all_rules(train_df)
    
    logger.info("Applying violation refactor to test...")
    test_df, _ = apply_all_rules(test_df)
    
    # Feature engineering
    logger.info("Making features for train...")
    train_df = make_features(train_df, is_train=True)
    
    logger.info("Making features for test...")
    test_df = make_features(test_df, is_train=False)
    
    # Get feature columns
    feature_cols, cat_cols = get_feature_columns(
        train_df,
        target_col=DATA_CFG.target_col,
        id_col=DATA_CFG.id_col,
        drop_cols=DATA_CFG.drop_cols
    )
    
    logger.info(f"Total features: {len(feature_cols)}")
    logger.info(f"Categorical features: {len(cat_cols)}")
    logger.info(f"Cat cols: {cat_cols}")
    
    # Quality checks
    quality_check(train_df, test_df, feature_cols, DATA_CFG.target_col)
    
    # Save to cache
    train_df.to_parquet(TRAIN_CFG.cache_dir / 'train_fe.parquet', index=False)
    test_df.to_parquet(TRAIN_CFG.cache_dir / 'test_fe.parquet', index=False)
    
    logger.info(f"✓ Saved train_fe.parquet ({len(train_df)} rows)")
    logger.info(f"✓ Saved test_fe.parquet ({len(test_df)} rows)")
