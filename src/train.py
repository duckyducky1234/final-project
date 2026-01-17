"""
Training Module
================
CatBoost training with K-Fold CV for Datastorm 2025.

Usage:
    python -m src.train --data_dir data --out_dir outputs --model catboost --cv 5
    
Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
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


# =============================================================================
# IMPORTS FROM LOCAL MODULES
# =============================================================================

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_CFG, CATBOOST_CFG, TRAIN_CFG
from src.validation.violation_refactor import apply_all_rules
from src.features import make_features, get_feature_columns, quality_check


# =============================================================================
# DATA LOADING & PREPARATION
# =============================================================================

def load_and_prepare_data(
    data_dir: Path,
    cache_dir: Path,
    use_cache: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train/test data, apply violation refactor, and feature engineering.
    """
    train_cache = cache_dir / 'train_fe.parquet'
    test_cache = cache_dir / 'test_fe.parquet'
    
    # Try loading from cache
    if use_cache and train_cache.exists() and test_cache.exists():
        logger.info("Loading from cache...")
        train_df = pd.read_parquet(train_cache)
        test_df = pd.read_parquet(test_cache)
        logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")
        return train_df, test_df
    
    # Load raw data
    logger.info("Loading raw data...")
    train_df = pd.read_csv(data_dir / 'train.csv')
    test_df = pd.read_csv(Path('example/input/test.csv'))
    
    logger.info(f"Raw train: {train_df.shape}, Raw test: {test_df.shape}")
    
    # Apply violation refactor
    logger.info("Applying violation refactor...")
    train_df, _ = apply_all_rules(train_df)
    test_df, _ = apply_all_rules(test_df)
    
    # Feature engineering
    logger.info("Feature engineering...")
    train_df = make_features(train_df, is_train=True)
    test_df = make_features(test_df, is_train=False)
    
    # Save to cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(train_cache, index=False)
    test_df.to_parquet(test_cache, index=False)
    logger.info(f"Saved cache to {cache_dir}")
    
    return train_df, test_df


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    cat_features: List[str],
    fold_idx: int,
    model_dir: Path,
    catboost_params: Dict
) -> Tuple[CatBoostRegressor, np.ndarray, pd.DataFrame, Dict]:
    """Train a single fold."""
    logger.info(f"\n{'='*60}")
    logger.info(f"FOLD {fold_idx + 1}")
    logger.info(f"{'='*60}")
    logger.info(f"Train: {X_train.shape}, Valid: {X_valid.shape}")
    
    # Create CatBoost pools
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    
    # Initialize model
    model = CatBoostRegressor(**catboost_params)
    
    # Train
    model.fit(
        train_pool,
        eval_set=valid_pool,
        verbose=catboost_params.get('verbose', 200)
    )
    
    # Predict on validation
    oof_pred = model.predict(X_valid)
    
    # Metrics (on log scale)
    rmse_log = np.sqrt(np.mean((oof_pred - y_valid) ** 2))
    
    # Metrics on original scale
    y_valid_orig = np.expm1(y_valid)
    oof_pred_orig = np.expm1(oof_pred)
    oof_pred_orig = np.maximum(oof_pred_orig, 0)
    rmse_orig = np.sqrt(np.mean((oof_pred_orig - y_valid_orig) ** 2))
    
    logger.info(f"Fold {fold_idx + 1} RMSE (log): {rmse_log:.6f}")
    logger.info(f"Fold {fold_idx + 1} RMSE (orig): {rmse_orig:.2f}")
    
    # Save model
    model_path = model_dir / f'catboost_fold{fold_idx}.cbm'
    model.save_model(str(model_path))
    logger.info(f"Model saved to {model_path}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    metrics = {
        'fold': fold_idx + 1,
        'rmse_log': float(rmse_log),
        'rmse_orig': float(rmse_orig),
        'best_iteration': model.best_iteration_,
        'n_train': len(X_train),
        'n_valid': len(X_valid),
    }
    
    return model, oof_pred, importance, metrics


def train_cv(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    target_col: str = 'Avg_Trans_Amount',
    n_folds: int = 5,
    random_state: int = 42,
    model_dir: Path = Path('outputs/models'),
    report_dir: Path = Path('outputs/reports'),
    oof_dir: Path = Path('outputs/oof'),
    catboost_params: Dict = None
) -> Tuple[List[CatBoostRegressor], np.ndarray, Dict]:
    """Train with K-Fold cross-validation."""
    if catboost_params is None:
        catboost_params = CATBOOST_CFG.to_dict()
    
    # Ensure directories exist
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare data
    X = train_df[feature_cols].copy()
    y_orig = train_df[target_col].values
    
    # Log transform target
    y_log = np.log1p(y_orig)
    
    logger.info(f"Target stats: min={y_orig.min():.2f}, max={y_orig.max():.2f}, mean={y_orig.mean():.2f}")
    logger.info(f"Log target stats: min={y_log.min():.4f}, max={y_log.max():.4f}, mean={y_log.mean():.4f}")
    
    # Get categorical features
    cat_features = [col for col in cat_cols if col in feature_cols]
    logger.info(f"Categorical features ({len(cat_features)}): {cat_features[:10]}...")
    
    # Initialize OOF arrays
    oof_log = np.zeros(len(train_df))
    
    # K-Fold
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    models = []
    all_importance = []
    fold_metrics = []
    
    for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X)):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y_log[train_idx], y_log[valid_idx]
        
        model, oof_pred, importance, metrics = train_fold(
            X_train, y_train, X_valid, y_valid,
            cat_features=cat_features,
            fold_idx=fold_idx,
            model_dir=model_dir,
            catboost_params=catboost_params
        )
        
        models.append(model)
        oof_log[valid_idx] = oof_pred
        fold_metrics.append(metrics)
        
        # Save feature importance
        importance['fold'] = fold_idx + 1
        all_importance.append(importance.head(50))
        importance.head(50).to_csv(report_dir / f'feature_importance_fold{fold_idx}.csv', index=False)
    
    # Compute original scale OOF
    oof_orig = np.expm1(oof_log)
    oof_orig = np.maximum(oof_orig, 0)
    
    # Overall CV metrics
    cv_rmse_log = np.sqrt(np.mean((oof_log - y_log) ** 2))
    cv_rmse_orig = np.sqrt(np.mean((oof_orig - y_orig) ** 2))
    
    logger.info(f"\n{'='*60}")
    logger.info("CV SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"CV RMSE (log): {cv_rmse_log:.6f}")
    logger.info(f"CV RMSE (orig): {cv_rmse_orig:.2f}")
    
    for m in fold_metrics:
        logger.info(f"  Fold {m['fold']}: RMSE_log={m['rmse_log']:.6f}, RMSE_orig={m['rmse_orig']:.2f}")
    
    # Save OOF predictions
    oof_df = train_df[[DATA_CFG.id_col, target_col]].copy()
    oof_df['oof_log'] = oof_log
    oof_df['oof_orig'] = oof_orig
    oof_df['error_log'] = oof_log - y_log
    oof_df['error_orig'] = oof_orig - y_orig
    oof_df.to_csv(oof_dir / 'oof_predictions.csv', index=False)
    logger.info(f"OOF saved to {oof_dir / 'oof_predictions.csv'}")
    
    # Save aggregated feature importance
    all_importance_df = pd.concat(all_importance)
    avg_importance = all_importance_df.groupby('feature')['importance'].mean().reset_index()
    avg_importance = avg_importance.sort_values('importance', ascending=False)
    avg_importance.to_csv(report_dir / 'feature_importance_avg.csv', index=False)
    
    # Save CV summary
    cv_summary = {
        'timestamp': datetime.now().isoformat(),
        'n_folds': n_folds,
        'n_samples': len(train_df),
        'n_features': len(feature_cols),
        'n_categorical': len(cat_features),
        'cv_rmse_log': float(cv_rmse_log),
        'cv_rmse_orig': float(cv_rmse_orig),
        'fold_metrics': fold_metrics,
        'random_state': random_state,
        'catboost_params': {k: str(v) for k, v in catboost_params.items()},
    }
    
    with open(report_dir / 'cv_summary.json', 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
    logger.info(f"CV summary saved to {report_dir / 'cv_summary.json'}")
    
    return models, oof_log, cv_summary


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train CatBoost model for Datastorm 2025')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--model', type=str, default='catboost', help='Model type')
    parser.add_argument('--cv', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--no_cache', action='store_true', help='Disable cache loading')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Update config paths
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    
    TRAIN_CFG.output_dir = out_dir
    TRAIN_CFG.model_dir = out_dir / 'models'
    TRAIN_CFG.oof_dir = out_dir / 'oof'
    TRAIN_CFG.submission_dir = out_dir / 'submissions'
    TRAIN_CFG.report_dir = out_dir / 'reports'
    TRAIN_CFG.cache_dir = out_dir / 'cache'
    TRAIN_CFG.ensure_dirs()
    
    logger.info("="*60)
    logger.info("DATASTORM 2025 - TRAINING PIPELINE")
    logger.info("="*60)
    logger.info(f"Data dir: {data_dir}")
    logger.info(f"Output dir: {out_dir}")
    logger.info(f"Model: {args.model}")
    logger.info(f"CV folds: {args.cv}")
    logger.info(f"Random seed: {args.seed}")
    
    # Load data
    train_df, test_df = load_and_prepare_data(
        data_dir=data_dir,
        cache_dir=TRAIN_CFG.cache_dir,
        use_cache=not args.no_cache
    )
    
    # Get feature columns
    feature_cols, cat_cols = get_feature_columns(
        train_df,
        target_col=DATA_CFG.target_col,
        id_col=DATA_CFG.id_col,
        drop_cols=DATA_CFG.drop_cols
    )
    
    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Categorical: {len(cat_cols)}")
    
    # Quality check
    quality_check(train_df, test_df, feature_cols, DATA_CFG.target_col)
    
    # Train
    catboost_params = CATBOOST_CFG.to_dict()
    catboost_params['random_seed'] = args.seed
    
    models, oof_log, cv_summary = train_cv(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        target_col=DATA_CFG.target_col,
        n_folds=args.cv,
        random_state=args.seed,
        model_dir=TRAIN_CFG.model_dir,
        report_dir=TRAIN_CFG.report_dir,
        oof_dir=TRAIN_CFG.oof_dir,
        catboost_params=catboost_params
    )
    
    logger.info("="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"CV RMSE (log): {cv_summary['cv_rmse_log']:.6f}")
    logger.info(f"CV RMSE (orig): {cv_summary['cv_rmse_orig']:.2f}")
    logger.info(f"Models saved to: {TRAIN_CFG.model_dir}")
    logger.info(f"Reports saved to: {TRAIN_CFG.report_dir}")


if __name__ == '__main__':
    main()
