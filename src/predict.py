"""
Prediction Module
==================
Load trained models and predict on test data for Datastorm 2025.

Usage:
    python -m src.predict --data_dir data --out_dir outputs --model catboost
    
Author: Data Science Team
Date: 2026-01-17
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from typing import List
import logging
from glob import glob

from catboost import CatBoostRegressor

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

from src.config import DATA_CFG, TRAIN_CFG
from src.validation.violation_refactor import apply_all_rules
from src.features import make_features, get_feature_columns


# =============================================================================
# PREDICTION FUNCTIONS
# =============================================================================

def load_test_data(cache_dir: Path, use_cache: bool = True) -> pd.DataFrame:
    """Load test data from cache or process from raw."""
    test_cache = cache_dir / 'test_fe.parquet'
    
    if use_cache and test_cache.exists():
        logger.info(f"Loading test from cache: {test_cache}")
        return pd.read_parquet(test_cache)
    
    # Load raw and process
    logger.info("Processing test data from raw...")
    test_df = pd.read_csv(Path('example/input/test.csv'))
    test_df, _ = apply_all_rules(test_df)
    test_df = make_features(test_df, is_train=False)
    
    # Save cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_df.to_parquet(test_cache, index=False)
    
    return test_df


def load_models(model_dir: Path, model_prefix: str = 'catboost') -> List[CatBoostRegressor]:
    """Load all fold models."""
    model_files = sorted(glob(str(model_dir / f'{model_prefix}_fold*.cbm')))
    
    if not model_files:
        raise FileNotFoundError(f"No models found in {model_dir}")
    
    logger.info(f"Found {len(model_files)} models")
    
    models = []
    for mf in model_files:
        model = CatBoostRegressor()
        model.load_model(mf)
        models.append(model)
        logger.info(f"  Loaded: {mf}")
    
    return models


def predict_ensemble(
    models: List[CatBoostRegressor],
    X: pd.DataFrame,
    use_log_target: bool = True
) -> np.ndarray:
    """
    Ensemble prediction by averaging across folds.
    
    Args:
        models: List of trained models
        X: Feature DataFrame
        use_log_target: Whether models were trained on log1p(y)
        
    Returns:
        Predictions on original scale
    """
    preds_log = np.zeros((len(X), len(models)))
    
    for i, model in enumerate(models):
        preds_log[:, i] = model.predict(X)
    
    # Average predictions (on log scale)
    pred_log_mean = preds_log.mean(axis=1)
    
    if use_log_target:
        # Inverse transform
        pred_orig = np.expm1(pred_log_mean)
        # Clamp to non-negative
        pred_orig = np.maximum(pred_orig, 0)
    else:
        pred_orig = pred_log_mean
    
    return pred_orig, pred_log_mean


def create_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    id_col: str = 'Customer_number',
    target_col: str = 'Avg_Trans_Amount',
    sample_submission_path: Path = None,
    output_path: Path = None
) -> pd.DataFrame:
    """
    Create submission file matching sample_submission format.
    
    Args:
        test_df: Test DataFrame with ID column
        predictions: Predicted values
        id_col: ID column name
        target_col: Target column name
        sample_submission_path: Path to sample submission (for column order)
        output_path: Path to save submission
        
    Returns:
        Submission DataFrame
    """
    # Create submission
    submission = pd.DataFrame({
        id_col: test_df[id_col],
        target_col: predictions
    })
    
    # Match sample submission format if available
    if sample_submission_path and sample_submission_path.exists():
        sample = pd.read_csv(sample_submission_path)
        # Ensure same column order
        submission = submission[sample.columns]
        logger.info(f"Matched format from {sample_submission_path}")
    
    # Validate
    assert not submission[target_col].isna().any(), "Submission has NaN values!"
    assert (submission[target_col] >= 0).all(), "Submission has negative values!"
    
    # Save
    if output_path:
        submission.to_csv(output_path, index=False)
        logger.info(f"Submission saved to: {output_path}")
    
    return submission


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Predict with CatBoost for Datastorm 2025')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--model', type=str, default='catboost', help='Model type')
    parser.add_argument('--no_cache', action='store_true', help='Disable cache loading')
    
    args = parser.parse_args()
    
    # Update config paths
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    
    model_dir = out_dir / 'models'
    cache_dir = out_dir / 'cache'
    submission_dir = out_dir / 'submissions'
    submission_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*60)
    logger.info("DATASTORM 2025 - PREDICTION PIPELINE")
    logger.info("="*60)
    
    # Load test data
    test_df = load_test_data(cache_dir, use_cache=not args.no_cache)
    logger.info(f"Test shape: {test_df.shape}")
    
    # Get feature columns (from train cache to ensure consistency)
    train_cache = cache_dir / 'train_fe.parquet'
    if train_cache.exists():
        train_df = pd.read_parquet(train_cache)
        feature_cols, cat_cols = get_feature_columns(
            train_df,
            target_col=DATA_CFG.target_col,
            id_col=DATA_CFG.id_col,
            drop_cols=DATA_CFG.drop_cols
        )
    else:
        raise FileNotFoundError(f"Train cache not found: {train_cache}. Run training first.")
    
    logger.info(f"Features: {len(feature_cols)}")
    
    # Check feature alignment
    missing_features = set(feature_cols) - set(test_df.columns)
    if missing_features:
        logger.warning(f"Missing features in test: {missing_features}")
        # Add missing features as 0
        for f in missing_features:
            test_df[f] = 0
    
    X_test = test_df[feature_cols]
    
    # Load models
    models = load_models(model_dir, model_prefix=args.model)
    
    # Predict
    logger.info("Predicting...")
    pred_orig, pred_log = predict_ensemble(models, X_test, use_log_target=True)
    
    logger.info(f"Predictions: min={pred_orig.min():.2f}, max={pred_orig.max():.2f}, mean={pred_orig.mean():.2f}")
    
    # Create submission
    sample_sub_path = Path('example/output/sample_submission.csv')
    submission = create_submission(
        test_df=test_df,
        predictions=pred_orig,
        id_col=DATA_CFG.id_col,
        target_col=DATA_CFG.target_col,
        sample_submission_path=sample_sub_path,
        output_path=submission_dir / 'submission_catboost.csv'
    )
    
    # Save debug file
    debug_df = test_df[[DATA_CFG.id_col]].copy()
    debug_df['pred_log'] = pred_log
    debug_df['pred_orig'] = pred_orig
    debug_df.to_csv(submission_dir / 'test_pred_debug.csv', index=False)
    logger.info(f"Debug saved to: {submission_dir / 'test_pred_debug.csv'}")
    
    logger.info("="*60)
    logger.info("PREDICTION COMPLETE")
    logger.info("="*60)
    logger.info(f"Submission: {submission_dir / 'submission_catboost.csv'}")
    print(f"\nSubmission preview:\n{submission.head()}")


if __name__ == '__main__':
    main()
