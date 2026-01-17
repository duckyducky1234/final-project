"""
A/B Test Module
================
Compare different clipping strategies for validation rules.

Strategies:
A) no_clip: Avg2 = Avg (no clipping, only flags)
B) clip_all: Clip CA/TD/Loan uniformly
C) current_best: CA mild-only clip, TD/Loan clip

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple
import logging
from datetime import datetime

from sklearn.model_selection import KFold
from catboost import CatBoostRegressor, Pool

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_CFG, CATBOOST_CFG, TRAIN_CFG
from src.validation.violation_refactor import (
    clean_columns, build_balance_bounds, avg_outside_bounds,
    tenure_rules, termdeposit_negative_rules, CFG
)
from src.features import make_features, get_feature_columns


# =============================================================================
# VARIANT PIPELINES
# =============================================================================

def apply_variant_no_clip(df: pd.DataFrame) -> pd.DataFrame:
    """Variant A: No clipping, just flags. Avg2 = Avg."""
    df = df.copy()
    df, _ = clean_columns(df)
    
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
        
        # Set Avg2 = Avg (no clipping)
        avg_col = f'Avg_{prefix}_Balance'
        if avg_col in df.columns:
            df[f'Avg2_{prefix}'] = df[avg_col]
            # Still compute flag
            lower = df[f'lower_{prefix}']
            upper = df[f'upper_{prefix}']
            tol = 1e-6 * (lower.abs() + upper.abs() + 1)
            df[f'flag_{prefix}_avg_outside'] = ((df[avg_col] < lower - tol) | (df[avg_col] > upper + tol)).astype(int)
    
    df = tenure_rules(df)
    df = termdeposit_negative_rules(df)
    
    return df


def apply_variant_clip_all(df: pd.DataFrame) -> pd.DataFrame:
    """Variant B: Clip all (CA/TD/Loan) uniformly."""
    df = df.copy()
    df, _ = clean_columns(df)
    
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
        
        avg_col = f'Avg_{prefix}_Balance'
        if avg_col in df.columns:
            lower = df[f'lower_{prefix}']
            upper = df[f'upper_{prefix}']
            tol = 1e-6 * (lower.abs() + upper.abs() + 1)
            
            # Always clip
            df[f'Avg2_{prefix}'] = df[avg_col].clip(lower=lower, upper=upper)
            df[f'flag_{prefix}_avg_outside'] = ((df[avg_col] < lower - tol) | (df[avg_col] > upper + tol)).astype(int)
    
    df = tenure_rules(df)
    df = termdeposit_negative_rules(df)
    
    return df


def apply_variant_current_best(df: pd.DataFrame) -> pd.DataFrame:
    """Variant C: Current best - CA mild-only clip, TD/Loan clip."""
    df = df.copy()
    df, _ = clean_columns(df)
    
    for prefix in CFG.BALANCE_PREFIXES:
        df = build_balance_bounds(df, prefix)
        df = avg_outside_bounds(df, prefix)  # Uses refactored logic
    
    df = tenure_rules(df)
    df = termdeposit_negative_rules(df)
    
    return df


# =============================================================================
# CV EVALUATION
# =============================================================================

def quick_cv(
    train_df: pd.DataFrame,
    feature_cols: list,
    cat_cols: list,
    target_col: str = 'Avg_Trans_Amount',
    n_folds: int = 3,
    random_state: int = 42
) -> Dict:
    """Quick CV evaluation for A/B testing."""
    X = train_df[feature_cols].copy()
    y_orig = train_df[target_col].values
    y_log = np.log1p(y_orig)
    
    cat_features = [col for col in cat_cols if col in feature_cols]
    
    # Reduced params for speed
    params = {
        'depth': 6,
        'learning_rate': 0.1,
        'iterations': 1000,
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'random_seed': random_state,
        'early_stopping_rounds': 50,
        'verbose': 0,
        'allow_writing_files': False,
    }
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    oof_log = np.zeros(len(train_df))
    
    for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X)):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y_log[train_idx], y_log[valid_idx]
        
        train_pool = Pool(X_train, y_train, cat_features=cat_features)
        valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
        
        model = CatBoostRegressor(**params)
        model.fit(train_pool, eval_set=valid_pool, verbose=0)
        
        oof_log[valid_idx] = model.predict(X_valid)
    
    # Metrics
    rmse_log = np.sqrt(np.mean((oof_log - y_log) ** 2))
    oof_orig = np.expm1(oof_log)
    oof_orig = np.maximum(oof_orig, 0)
    rmse_orig = np.sqrt(np.mean((oof_orig - y_orig) ** 2))
    
    return {
        'rmse_log': float(rmse_log),
        'rmse_orig': float(rmse_orig),
    }


# =============================================================================
# MAIN A/B TEST
# =============================================================================

def run_ab_test(data_dir: Path = Path('data'), out_dir: Path = Path('outputs')):
    """Run A/B test comparing 3 clipping strategies."""
    logger.info("="*60)
    logger.info("A/B TEST: Clipping Strategies")
    logger.info("="*60)
    
    # Load raw data
    train_raw = pd.read_csv(data_dir / 'train.csv')
    logger.info(f"Loaded train: {train_raw.shape}")
    
    variants = {
        'A_no_clip': apply_variant_no_clip,
        'B_clip_all': apply_variant_clip_all,
        'C_current_best': apply_variant_current_best,
    }
    
    results = {}
    
    for name, apply_fn in variants.items():
        logger.info(f"\n{'='*40}")
        logger.info(f"Testing variant: {name}")
        logger.info(f"{'='*40}")
        
        # Apply variant
        train_df = apply_fn(train_raw.copy())
        train_df = make_features(train_df, is_train=True)
        
        # Get features
        feature_cols, cat_cols = get_feature_columns(
            train_df,
            target_col=DATA_CFG.target_col,
            id_col=DATA_CFG.id_col,
            drop_cols=DATA_CFG.drop_cols
        )
        
        # Quick CV
        metrics = quick_cv(
            train_df, feature_cols, cat_cols,
            target_col=DATA_CFG.target_col,
            n_folds=3,
            random_state=42
        )
        
        results[name] = metrics
        logger.info(f"{name}: RMSE_log={metrics['rmse_log']:.6f}, RMSE_orig={metrics['rmse_orig']:.2f}")
    
    # Summary table
    logger.info("\n" + "="*60)
    logger.info("A/B TEST SUMMARY")
    logger.info("="*60)
    
    summary_df = pd.DataFrame(results).T
    summary_df = summary_df.sort_values('rmse_log')
    
    print("\n")
    print(summary_df.to_string())
    print("\n")
    
    # Save results
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / 'reports' / 'ab_test_results.json'
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': results,
        }, f, indent=2)
    
    logger.info(f"Results saved to: {results_path}")
    
    # Winner
    winner = summary_df.index[0]
    logger.info(f"\n🏆 WINNER: {winner} (RMSE_log={results[winner]['rmse_log']:.6f})")
    
    return results


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='A/B Test for Datastorm 2025')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Output directory')
    
    args = parser.parse_args()
    
    run_ab_test(Path(args.data_dir), Path(args.out_dir))
