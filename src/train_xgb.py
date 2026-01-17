"""
XGBoost Training Script
========================
Quick XGBoost training with K-Fold CV for comparison with CatBoost.

Usage:
    python -m src.train_xgb --variant A_no_clip --folds 5 --seed 42

Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import logging
from datetime import datetime

from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_CFG, TRAIN_CFG
from src.variants import get_variant, list_variants
from src.features import make_features, get_feature_columns


# =============================================================================
# XGBoost CONFIG
# =============================================================================

XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 8,
    'learning_rate': 0.05,
    'n_estimators': 20000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 3.0,
    'reg_alpha': 0.1,
    'random_state': 42,
    'n_jobs': -1,
    'early_stopping_rounds': 200,
    'verbosity': 1,
}


# =============================================================================
# DATA PREPARATION
# =============================================================================

def prepare_data_for_xgb(
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    label_encoders: Dict[str, LabelEncoder] = None,
    fit: bool = True
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Prepare data for XGBoost by encoding categorical features.
    
    Args:
        df: Input DataFrame
        feature_cols: List of feature column names
        cat_cols: List of categorical column names
        label_encoders: Pre-fitted label encoders (for test data)
        fit: Whether to fit encoders
        
    Returns:
        Tuple of (encoded DataFrame, label_encoders dict)
    """
    X = df[feature_cols].copy()
    
    if label_encoders is None:
        label_encoders = {}
    
    for col in cat_cols:
        if col not in X.columns:
            continue
        
        if fit:
            le = LabelEncoder()
            # Handle unseen values
            X[col] = X[col].astype(str)
            le.fit(X[col])
            label_encoders[col] = le
        else:
            le = label_encoders.get(col)
            if le is None:
                continue
            X[col] = X[col].astype(str)
        
        # Transform with handling for unseen values
        X[col] = X[col].map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    
    return X, label_encoders


# =============================================================================
# TRAINING
# =============================================================================

def train_xgb_cv(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    target_col: str,
    n_folds: int = 5,
    seed: int = 42,
    model_dir: Path = Path('outputs/models'),
    report_dir: Path = Path('outputs/reports'),
    oof_dir: Path = Path('outputs/oof'),
) -> Dict:
    """Train XGBoost with K-Fold CV."""
    
    # Prepare target
    y_orig = train_df[target_col].values
    y_log = np.log1p(y_orig)
    
    logger.info(f"Target: min={y_orig.min():.0f}, max={y_orig.max():.0f}, mean={y_orig.mean():.0f}")
    logger.info(f"y_log: min={y_log.min():.4f}, max={y_log.max():.4f}, mean={y_log.mean():.4f}")
    
    # Prepare features
    X, label_encoders = prepare_data_for_xgb(train_df, feature_cols, cat_cols, fit=True)
    
    logger.info(f"X shape: {X.shape}")
    logger.info(f"Categorical encoded: {len(cat_cols)}")
    
    # Initialize
    oof_log = np.zeros(len(train_df))
    fold_metrics = []
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    params = XGBOOST_PARAMS.copy()
    params['random_state'] = seed
    
    logger.info(f"\n{'═'*60}")
    logger.info(f"XGBOOST {n_folds}-FOLD CROSS VALIDATION")
    logger.info(f"{'═'*60}")
    
    for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X)):
        logger.info(f"\n{'─'*60}")
        logger.info(f"FOLD {fold_idx + 1}")
        logger.info(f"{'─'*60}")
        
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y_log[train_idx], y_log[valid_idx]
        
        logger.info(f"Train: {len(X_train):,} | Valid: {len(X_valid):,}")
        
        # Train
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=200
        )
        
        # Predict
        oof_pred = model.predict(X_valid)
        oof_log[valid_idx] = oof_pred
        
        # Metrics
        rmse_log = np.sqrt(np.mean((oof_pred - y_valid) ** 2))
        
        y_valid_orig = np.expm1(y_valid)
        oof_pred_orig = np.expm1(oof_pred)
        oof_pred_orig = np.maximum(oof_pred_orig, 0)
        rmse_orig = np.sqrt(np.mean((oof_pred_orig - y_valid_orig) ** 2))
        
        logger.info(f"Fold {fold_idx + 1} | RMSE_log: {rmse_log:.6f} | RMSE_orig: {rmse_orig:,.0f}")
        
        # Save model
        model_path = model_dir / f'xgboost_fold{fold_idx}.json'
        model.save_model(str(model_path))
        
        fold_metrics.append({
            'fold': fold_idx + 1,
            'rmse_log': float(rmse_log),
            'rmse_orig': float(rmse_orig),
            'best_iteration': model.best_iteration,
        })
    
    # Overall metrics
    oof_orig = np.expm1(oof_log)
    oof_orig = np.maximum(oof_orig, 0)
    
    cv_rmse_log = np.sqrt(np.mean((oof_log - y_log) ** 2))
    cv_rmse_orig = np.sqrt(np.mean((oof_orig - y_orig) ** 2))
    
    fold_rmse_log = [m['rmse_log'] for m in fold_metrics]
    fold_rmse_orig = [m['rmse_orig'] for m in fold_metrics]
    
    mean_rmse_log = np.mean(fold_rmse_log)
    std_rmse_log = np.std(fold_rmse_log)
    mean_rmse_orig = np.mean(fold_rmse_orig)
    std_rmse_orig = np.std(fold_rmse_orig)
    
    # Save OOF
    oof_df = pd.DataFrame({
        'Customer_number': train_df[DATA_CFG.id_col].values if DATA_CFG.id_col in train_df.columns else range(len(train_df)),
        'y_true': y_orig,
        'y_log_true': y_log,
        'pred_log': oof_log,
        'pred_orig': oof_orig,
    })
    oof_path = oof_dir / 'oof_pred_xgboost.csv'
    oof_df.to_csv(oof_path, index=False)
    
    # Save fold metrics
    fold_df = pd.DataFrame(fold_metrics)
    fold_path = report_dir / 'cv_scores_xgboost.csv'
    fold_df.to_csv(fold_path, index=False)
    
    # Summary
    summary = {
        'model': 'XGBoost',
        'timestamp': datetime.now().isoformat(),
        'n_folds': n_folds,
        'seed': seed,
        'n_samples': len(train_df),
        'n_features': len(feature_cols),
        'overall': {
            'rmse_log': float(cv_rmse_log),
            'rmse_orig': float(cv_rmse_orig),
        },
        'fold_mean': {
            'rmse_log': float(mean_rmse_log),
            'rmse_orig': float(mean_rmse_orig),
        },
        'fold_std': {
            'rmse_log': float(std_rmse_log),
            'rmse_orig': float(std_rmse_orig),
        },
        'fold_metrics': fold_metrics,
    }
    
    summary_path = report_dir / 'cv_summary_xgboost.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n")
    print("╔" + "═"*60 + "╗")
    print("║" + " "*15 + "XGBOOST TRAINING COMPLETE" + " "*20 + "║")
    print("╠" + "═"*60 + "╣")
    print(f"║  Overall OOF RMSE (log):   {cv_rmse_log:.6f}" + " "*26 + "║")
    print(f"║  Overall OOF RMSE (orig):  {cv_rmse_orig:,.0f} VND" + " "*(26-len(f"{cv_rmse_orig:,.0f}")) + "║")
    print("╠" + "─"*60 + "╣")
    print(f"║  Fold Mean ± Std (log):    {mean_rmse_log:.6f} ± {std_rmse_log:.6f}" + " "*18 + "║")
    print(f"║  Fold Mean ± Std (orig):   {mean_rmse_orig:,.0f} ± {std_rmse_orig:,.0f} VND" + " "*(18-len(f"{mean_rmse_orig:,.0f}")-len(f"{std_rmse_orig:,.0f}")) + "║")
    print("╠" + "═"*60 + "╣")
    print(f"║  OOF saved: {str(oof_path):<47}║")
    print(f"║  Summary:   {str(summary_path):<47}║")
    print("╚" + "═"*60 + "╝")
    print("\n")
    
    return summary


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train XGBoost for Datastorm 2025')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--out_dir', type=str, default='outputs')
    parser.add_argument('--variant', type=str, default='A_no_clip', choices=list_variants())
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    model_dir = out_dir / 'models'
    oof_dir = out_dir / 'oof'
    report_dir = out_dir / 'reports'
    cache_dir = out_dir / 'cache'
    
    for d in [model_dir, oof_dir, report_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    logger.info("╔" + "═"*50 + "╗")
    logger.info("║" + " "*10 + "XGBOOST TRAINING" + " "*24 + "║")
    logger.info("╚" + "═"*50 + "╝")
    logger.info(f"Variant: {args.variant}")
    logger.info(f"Folds:   {args.folds}")
    logger.info(f"Seed:    {args.seed}")
    
    # Load data from cache if available
    cache_path = cache_dir / f'train_fe_{args.variant}.parquet'
    if cache_path.exists():
        logger.info(f"Loading from cache: {cache_path}")
        train_df = pd.read_parquet(cache_path)
    else:
        logger.info("Loading and processing data...")
        train_df = pd.read_csv(data_dir / 'train.csv')
        apply_fn = get_variant(args.variant)
        train_df, _ = apply_fn(train_df)
        train_df = make_features(train_df, is_train=True)
    
    logger.info(f"Data shape: {train_df.shape}")
    
    # Get features
    feature_cols, cat_cols = get_feature_columns(
        train_df,
        target_col=DATA_CFG.target_col,
        id_col=DATA_CFG.id_col,
        drop_cols=DATA_CFG.drop_cols
    )
    
    logger.info(f"Features: {len(feature_cols)}, Categorical: {len(cat_cols)}")
    
    # Train
    summary = train_xgb_cv(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        target_col=DATA_CFG.target_col,
        n_folds=args.folds,
        seed=args.seed,
        model_dir=model_dir,
        report_dir=report_dir,
        oof_dir=oof_dir,
    )
    
    return summary


if __name__ == '__main__':
    main()
