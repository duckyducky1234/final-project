"""
Training CV Module
===================
CatBoost training with K-Fold CV for Datastorm 2025.
Proper OOF handling, metrics reporting, and sanity checks.

Usage:
    python -m src.train_cv --data_dir data --out_dir outputs --variant A_no_clip --folds 5 --seed 42
    python -m src.train_cv --data_dir data --out_dir outputs --variant A_no_clip --holdout 0.1 --seed 42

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

from sklearn.model_selection import KFold, train_test_split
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
from src.variants import get_variant, list_variants
from src.features import make_features, get_feature_columns


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Signed log1p: sign(x) * log1p(|x|) - robust to negatives."""
    return np.sign(x) * np.log1p(np.abs(x))


def detect_categorical_cols(
    df: pd.DataFrame,
    feature_cols: List[str],
    nunique_threshold: int = 20
) -> List[str]:
    """
    Detect categorical columns from feature columns.
    
    Args:
        df: DataFrame
        feature_cols: List of feature column names
        nunique_threshold: Max unique values for int columns to be categorical
        
    Returns:
        List of categorical column names
    """
    cat_cols = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        if df[col].dtype == 'object':
            cat_cols.append(col)
        elif df[col].dtype in ['int64', 'int32', 'int16', 'int8']:
            if df[col].nunique() <= nunique_threshold:
                cat_cols.append(col)
    return cat_cols


# =============================================================================
# DATA LOADING
# =============================================================================

def load_and_prepare_train(
    data_dir: Path,
    variant: str = 'A_no_clip',
    cache_dir: Optional[Path] = None,
    use_cache: bool = False
) -> pd.DataFrame:
    """
    Load train data and apply variant pipeline + feature engineering.
    
    Args:
        data_dir: Directory containing train.csv
        variant: Variant name (A_no_clip, B_clip_all, C_current_best)
        cache_dir: Optional cache directory
        use_cache: Whether to use cached data
        
    Returns:
        Processed DataFrame with features
    """
    cache_path = cache_dir / f'train_fe_{variant}.parquet' if cache_dir else None
    
    if use_cache and cache_path and cache_path.exists():
        logger.info(f"Loading from cache: {cache_path}")
        return pd.read_parquet(cache_path)
    
    # Load raw data
    logger.info(f"Loading raw train data from {data_dir / 'train.csv'}")
    train_df = pd.read_csv(data_dir / 'train.csv')
    logger.info(f"Raw shape: {train_df.shape}")
    
    # Apply variant pipeline
    logger.info(f"Applying variant: {variant}")
    apply_fn = get_variant(variant)
    train_df, _ = apply_fn(train_df)
    
    # Feature engineering
    logger.info("Applying feature engineering...")
    train_df = make_features(train_df, is_train=True)
    
    # Save cache
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(cache_path, index=False)
        logger.info(f"Saved cache to {cache_path}")
    
    return train_df


# =============================================================================
# SANITY CHECKS
# =============================================================================

def sanity_check_before_train(
    X: pd.DataFrame,
    y: np.ndarray,
    cat_cols: List[str],
    feature_cols: List[str]
) -> None:
    """Run sanity checks before training."""
    logger.info("=" * 60)
    logger.info("SANITY CHECK: BEFORE TRAINING")
    logger.info("=" * 60)
    
    # Shape info
    n_samples, n_features = X.shape
    n_cat = len(cat_cols)
    n_num = n_features - n_cat
    
    logger.info(f"X shape: {X.shape}")
    logger.info(f"  Categorical features: {n_cat}")
    logger.info(f"  Numeric features: {n_num}")
    
    # Check for NaN/Inf in numeric columns
    numeric_cols = [c for c in feature_cols if c not in cat_cols and X[c].dtype in ['float64', 'float32', 'int64', 'int32']]
    nan_count = X[numeric_cols].isna().sum().sum()
    inf_count = np.isinf(X[numeric_cols].select_dtypes(include=[np.number])).sum().sum()
    
    if nan_count > 0:
        logger.warning(f"⚠ NaN count in X: {nan_count}")
    else:
        logger.info("✓ No NaN in X")
    
    if inf_count > 0:
        logger.warning(f"⚠ Inf count in X: {inf_count}")
    else:
        logger.info("✓ No Inf in X")
    
    # Check target
    if np.any(np.isnan(y)):
        logger.warning(f"⚠ NaN in target!")
    else:
        logger.info("✓ No NaN in target")
    
    if np.any(y < 0):
        neg_count = (y < 0).sum()
        logger.warning(f"⚠ {neg_count} negative values in target! Will use signed_log1p.")
    else:
        logger.info("✓ Target >= 0 (will use log1p)")
    
    # Target stats
    logger.info(f"Target stats: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}")
    
    logger.info("=" * 60)


def sanity_check_after_cv(
    pred_orig: np.ndarray,
    y_orig: np.ndarray
) -> None:
    """Run sanity checks after CV."""
    logger.info("=" * 60)
    logger.info("SANITY CHECK: AFTER CV")
    logger.info("=" * 60)
    
    # Check predictions
    nan_count = np.isnan(pred_orig).sum()
    inf_count = np.isinf(pred_orig).sum()
    neg_count = (pred_orig < 0).sum()
    
    if nan_count > 0:
        logger.error(f"✗ NaN in predictions: {nan_count}")
    else:
        logger.info("✓ No NaN in predictions")
    
    if inf_count > 0:
        logger.error(f"✗ Inf in predictions: {inf_count}")
    else:
        logger.info("✓ No Inf in predictions")
    
    if neg_count > 0:
        logger.warning(f"⚠ {neg_count} negative predictions (will clip to 0)")
        pred_orig = np.maximum(pred_orig, 0)
    else:
        logger.info("✓ All predictions >= 0")
    
    # Quantiles
    quantiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    pred_quantiles = np.quantile(pred_orig, quantiles)
    true_quantiles = np.quantile(y_orig, quantiles)
    
    logger.info("Prediction quantiles vs True:")
    logger.info(f"{'Quantile':<10} {'Pred':>15} {'True':>15}")
    logger.info("-" * 40)
    for q, pq, tq in zip(quantiles, pred_quantiles, true_quantiles):
        logger.info(f"p{int(q*100):<8} {pq:>15,.0f} {tq:>15,.0f}")
    
    logger.info("=" * 60)


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_single_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    cat_features: List[str],
    fold_idx: int,
    model_dir: Path,
    catboost_params: Dict
) -> Tuple[CatBoostRegressor, np.ndarray, Dict]:
    """
    Train a single fold.
    
    Returns:
        Tuple of (model, oof_predictions, fold_metrics)
    """
    logger.info(f"\n{'─'*60}")
    logger.info(f"FOLD {fold_idx + 1}")
    logger.info(f"{'─'*60}")
    logger.info(f"Train: {X_train.shape[0]:,} | Valid: {X_valid.shape[0]:,}")
    
    # Create pools
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    
    # Train
    model = CatBoostRegressor(**catboost_params)
    model.fit(train_pool, eval_set=valid_pool, verbose=catboost_params.get('verbose', 200))
    
    # Predict
    oof_pred = model.predict(X_valid)
    
    # Metrics on log scale
    rmse_log = np.sqrt(np.mean((oof_pred - y_valid) ** 2))
    
    # Metrics on original scale
    y_valid_orig = np.expm1(y_valid)
    oof_pred_orig = np.expm1(oof_pred)
    oof_pred_orig = np.maximum(oof_pred_orig, 0)  # Clip negatives
    rmse_orig = np.sqrt(np.mean((oof_pred_orig - y_valid_orig) ** 2))
    
    logger.info(f"Fold {fold_idx + 1} | RMSE_log: {rmse_log:.6f} | RMSE_orig: {rmse_orig:,.0f}")
    
    # Save model
    model_path = model_dir / f'catboost_fold{fold_idx}.cbm'
    model.save_model(str(model_path))
    
    metrics = {
        'fold': fold_idx + 1,
        'rmse_log': float(rmse_log),
        'rmse_orig': float(rmse_orig),
        'best_iteration': model.best_iteration_,
        'n_train': len(X_train),
        'n_valid': len(X_valid),
    }
    
    return model, oof_pred, metrics


def train_cv(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    target_col: str,
    id_col: str,
    n_folds: int,
    seed: int,
    model_dir: Path,
    oof_dir: Path,
    report_dir: Path,
    catboost_params: Dict
) -> Tuple[List[CatBoostRegressor], np.ndarray, Dict]:
    """
    Train with K-Fold cross-validation.
    
    Returns:
        Tuple of (models, oof_predictions_log, cv_summary)
    """
    # Prepare data
    X = train_df[feature_cols].copy()
    y_orig = train_df[target_col].values
    
    # Check for negative target
    has_negative = np.any(y_orig < 0)
    if has_negative:
        logger.warning("⚠ Target has negative values! Using signed_log1p instead of log1p.")
        y_log = signed_log1p(y_orig)
    else:
        y_log = np.log1p(y_orig)
    
    logger.info(f"Target transform: {'signed_log1p' if has_negative else 'log1p'}")
    logger.info(f"y_log stats: min={y_log.min():.4f}, max={y_log.max():.4f}, mean={y_log.mean():.4f}")
    
    # Categorical features
    cat_features = [c for c in cat_cols if c in feature_cols]
    
    # Sanity check
    sanity_check_before_train(X, y_orig, cat_features, feature_cols)
    
    # Initialize
    oof_log = np.zeros(len(train_df))
    fold_ids = np.zeros(len(train_df), dtype=int)
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    models = []
    fold_metrics = []
    
    logger.info(f"\n{'═'*60}")
    logger.info(f"STARTING {n_folds}-FOLD CROSS VALIDATION")
    logger.info(f"{'═'*60}")
    
    for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X)):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y_log[train_idx], y_log[valid_idx]
        
        model, oof_pred, metrics = train_single_fold(
            X_train, y_train, X_valid, y_valid,
            cat_features=cat_features,
            fold_idx=fold_idx,
            model_dir=model_dir,
            catboost_params=catboost_params
        )
        
        models.append(model)
        oof_log[valid_idx] = oof_pred
        fold_ids[valid_idx] = fold_idx + 1
        fold_metrics.append(metrics)
    
    # Compute OOF predictions on original scale
    oof_orig = np.expm1(oof_log)
    oof_orig = np.maximum(oof_orig, 0)  # Clip negatives
    
    # Overall metrics
    cv_rmse_log = np.sqrt(np.mean((oof_log - y_log) ** 2))
    cv_rmse_orig = np.sqrt(np.mean((oof_orig - y_orig) ** 2))
    
    # Fold statistics
    fold_rmse_log = [m['rmse_log'] for m in fold_metrics]
    fold_rmse_orig = [m['rmse_orig'] for m in fold_metrics]
    
    mean_rmse_log = np.mean(fold_rmse_log)
    std_rmse_log = np.std(fold_rmse_log)
    mean_rmse_orig = np.mean(fold_rmse_orig)
    std_rmse_orig = np.std(fold_rmse_orig)
    
    # Sanity check after CV
    sanity_check_after_cv(oof_orig, y_orig)
    
    # Save OOF predictions
    oof_df = pd.DataFrame({
        id_col: train_df[id_col].values if id_col in train_df.columns else range(len(train_df)),
        'y_true': y_orig,
        'y_log_true': y_log,
        'pred_log': oof_log,
        'pred_orig': oof_orig,
        'fold_id': fold_ids,
    })
    oof_path = oof_dir / 'oof_pred.csv'
    oof_df.to_csv(oof_path, index=False)
    logger.info(f"OOF predictions saved to: {oof_path}")
    
    # Save fold metrics
    fold_df = pd.DataFrame(fold_metrics)
    fold_path = report_dir / 'cv_scores.csv'
    fold_df.to_csv(fold_path, index=False)
    logger.info(f"Fold metrics saved to: {fold_path}")
    
    # CV Summary
    cv_summary = {
        'timestamp': datetime.now().isoformat(),
        'n_folds': n_folds,
        'seed': seed,
        'n_samples': len(train_df),
        'n_features': len(feature_cols),
        'n_categorical': len(cat_features),
        'target_transform': 'signed_log1p' if has_negative else 'log1p',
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
    
    summary_path = report_dir / 'cv_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    logger.info(f"CV summary saved to: {summary_path}")
    
    return models, oof_log, cv_summary


# =============================================================================
# HOLDOUT TEST (OPTIONAL)
# =============================================================================

def train_holdout(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    target_col: str,
    holdout_ratio: float,
    seed: int,
    catboost_params: Dict
) -> Dict:
    """
    Quick holdout test (90/10 or similar split).
    
    Returns:
        Dict with holdout metrics
    """
    logger.info(f"\n{'═'*60}")
    logger.info(f"HOLDOUT TEST ({(1-holdout_ratio)*100:.0f}/{holdout_ratio*100:.0f} split)")
    logger.info(f"{'═'*60}")
    
    X = train_df[feature_cols].copy()
    y_orig = train_df[target_col].values
    y_log = np.log1p(y_orig)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=holdout_ratio, random_state=seed
    )
    
    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    
    cat_features = [c for c in cat_cols if c in feature_cols]
    
    # Train
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)
    
    model = CatBoostRegressor(**catboost_params)
    model.fit(train_pool, eval_set=test_pool, verbose=catboost_params.get('verbose', 200))
    
    # Predict
    pred_log = model.predict(X_test)
    pred_orig = np.expm1(pred_log)
    pred_orig = np.maximum(pred_orig, 0)
    
    y_test_orig = np.expm1(y_test)
    
    # Metrics
    rmse_log = np.sqrt(np.mean((pred_log - y_test) ** 2))
    rmse_orig = np.sqrt(np.mean((pred_orig - y_test_orig) ** 2))
    
    logger.info(f"Holdout RMSE_log: {rmse_log:.6f}")
    logger.info(f"Holdout RMSE_orig: {rmse_orig:,.0f}")
    
    return {
        'holdout_ratio': holdout_ratio,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'rmse_log': float(rmse_log),
        'rmse_orig': float(rmse_orig),
    }


# =============================================================================
# PRINT FINAL SUMMARY
# =============================================================================

def print_final_summary(
    variant: str,
    cv_summary: Dict,
    holdout_result: Optional[Dict],
    model_dir: Path,
    oof_dir: Path,
    report_dir: Path
) -> None:
    """Print beautiful final summary."""
    print("\n")
    print("╔" + "═"*70 + "╗")
    print("║" + " "*20 + "TRAINING COMPLETE" + " "*33 + "║")
    print("╠" + "═"*70 + "╣")
    
    print(f"║  Variant: {variant:<59}║")
    print(f"║  Samples: {cv_summary['n_samples']:,}  |  Features: {cv_summary['n_features']}  |  Categorical: {cv_summary['n_categorical']:<10}║")
    print("╠" + "═"*70 + "╣")
    
    print("║  CROSS-VALIDATION RESULTS" + " "*44 + "║")
    print("╠" + "─"*70 + "╣")
    
    ov = cv_summary['overall']
    fm = cv_summary['fold_mean']
    fs = cv_summary['fold_std']
    
    print(f"║  Overall OOF RMSE (log):   {ov['rmse_log']:.6f}" + " "*36 + "║")
    print(f"║  Overall OOF RMSE (orig):  {ov['rmse_orig']:,.0f} VND" + " "*(36-len(f"{ov['rmse_orig']:,.0f}")) + "║")
    print("╠" + "─"*70 + "╣")
    print(f"║  Fold Mean ± Std (log):    {fm['rmse_log']:.6f} ± {fs['rmse_log']:.6f}" + " "*28 + "║")
    print(f"║  Fold Mean ± Std (orig):   {fm['rmse_orig']:,.0f} ± {fs['rmse_orig']:,.0f} VND" + " "*(28-len(f"{fm['rmse_orig']:,.0f}")-len(f"{fs['rmse_orig']:,.0f}")) + "║")
    
    if holdout_result:
        print("╠" + "─"*70 + "╣")
        print("║  HOLDOUT TEST" + " "*56 + "║")
        print(f"║  Holdout RMSE (log):       {holdout_result['rmse_log']:.6f}" + " "*36 + "║")
        print(f"║  Holdout RMSE (orig):      {holdout_result['rmse_orig']:,.0f} VND" + " "*(36-len(f"{holdout_result['rmse_orig']:,.0f}")) + "║")
    
    print("╠" + "═"*70 + "╣")
    print("║  OUTPUT FILES" + " "*56 + "║")
    print(f"║  • Models:  {str(model_dir):<57}║")
    print(f"║  • OOF:     {str(oof_dir / 'oof_pred.csv'):<57}║")
    print(f"║  • Scores:  {str(report_dir / 'cv_scores.csv'):<57}║")
    print(f"║  • Summary: {str(report_dir / 'cv_summary.json'):<57}║")
    print("╚" + "═"*70 + "╝")
    print("\n")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train CatBoost with K-Fold CV for Datastorm 2025',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m src.train_cv --variant A_no_clip --folds 5 --seed 42
    python -m src.train_cv --variant A_no_clip --holdout 0.1 --seed 42
    python -m src.train_cv --variant B_clip_all --folds 3 --seed 123
        """
    )
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--variant', type=str, default='A_no_clip', 
                        choices=list_variants(), help='Variant to use')
    parser.add_argument('--folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--holdout', type=float, default=None, 
                        help='Optional holdout ratio (e.g., 0.1 for 90/10 split)')
    parser.add_argument('--no_cache', action='store_true', help='Disable cache')
    
    args = parser.parse_args()
    
    # Setup paths
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    model_dir = out_dir / 'models'
    oof_dir = out_dir / 'oof'
    report_dir = out_dir / 'reports'
    cache_dir = out_dir / 'cache'
    
    for d in [model_dir, oof_dir, report_dir, cache_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    logger.info("╔" + "═"*60 + "╗")
    logger.info("║" + " "*15 + "DATASTORM 2025 - TRAIN CV" + " "*20 + "║")
    logger.info("╚" + "═"*60 + "╝")
    logger.info(f"Variant:     {args.variant}")
    logger.info(f"Folds:       {args.folds}")
    logger.info(f"Seed:        {args.seed}")
    logger.info(f"Holdout:     {args.holdout if args.holdout else 'None'}")
    logger.info(f"Data dir:    {data_dir}")
    logger.info(f"Output dir:  {out_dir}")
    
    # Load and prepare data
    train_df = load_and_prepare_train(
        data_dir=data_dir,
        variant=args.variant,
        cache_dir=cache_dir,
        use_cache=not args.no_cache
    )
    
    logger.info(f"Prepared data shape: {train_df.shape}")
    
    # Get feature columns
    feature_cols, cat_cols = get_feature_columns(
        train_df,
        target_col=DATA_CFG.target_col,
        id_col=DATA_CFG.id_col,
        drop_cols=DATA_CFG.drop_cols
    )
    
    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Categorical: {len(cat_cols)}")
    
    # CatBoost params
    catboost_params = CATBOOST_CFG.to_dict()
    catboost_params['random_seed'] = args.seed
    
    # Run CV
    models, oof_log, cv_summary = train_cv(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        target_col=DATA_CFG.target_col,
        id_col=DATA_CFG.id_col,
        n_folds=args.folds,
        seed=args.seed,
        model_dir=model_dir,
        oof_dir=oof_dir,
        report_dir=report_dir,
        catboost_params=catboost_params
    )
    
    cv_summary['variant'] = args.variant
    
    # Optional holdout test
    holdout_result = None
    if args.holdout:
        holdout_result = train_holdout(
            train_df=train_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            target_col=DATA_CFG.target_col,
            holdout_ratio=args.holdout,
            seed=args.seed,
            catboost_params=catboost_params
        )
        cv_summary['holdout'] = holdout_result
        
        # Re-save summary with holdout
        with open(report_dir / 'cv_summary.json', 'w') as f:
            json.dump(cv_summary, f, indent=2)
    
    # Print final summary
    print_final_summary(
        variant=args.variant,
        cv_summary=cv_summary,
        holdout_result=holdout_result,
        model_dir=model_dir,
        oof_dir=oof_dir,
        report_dir=report_dir
    )


if __name__ == '__main__':
    main()
