#!/bin/bash
# =============================================================================
# Datastorm 2025 - Run Script
# =============================================================================
# Usage:
#   ./run.sh train      # Train with 5-fold CV
#   ./run.sh predict    # Predict on test set
#   ./run.sh all        # Train + Predict
#   ./run.sh ab_test    # Run A/B test
# =============================================================================

set -e

DATA_DIR="data"
OUT_DIR="outputs"
CV_FOLDS=5
MODEL="catboost"

case "$1" in
    train)
        echo "=========================================="
        echo "Training with ${CV_FOLDS}-fold CV..."
        echo "=========================================="
        python -m src.train --data_dir ${DATA_DIR} --out_dir ${OUT_DIR} --model ${MODEL} --cv ${CV_FOLDS}
        ;;
    
    predict)
        echo "=========================================="
        echo "Predicting on test set..."
        echo "=========================================="
        python -m src.predict --data_dir ${DATA_DIR} --out_dir ${OUT_DIR} --model ${MODEL}
        ;;
    
    all)
        echo "=========================================="
        echo "Full Pipeline: Train + Predict"
        echo "=========================================="
        python -m src.train --data_dir ${DATA_DIR} --out_dir ${OUT_DIR} --model ${MODEL} --cv ${CV_FOLDS}
        python -m src.predict --data_dir ${DATA_DIR} --out_dir ${OUT_DIR} --model ${MODEL}
        ;;
    
    ab_test)
        echo "=========================================="
        echo "Running A/B Test..."
        echo "=========================================="
        python -m src.ab_test --data_dir ${DATA_DIR} --out_dir ${OUT_DIR}
        ;;
    
    features)
        echo "=========================================="
        echo "Feature Engineering Only..."
        echo "=========================================="
        python -m src.features
        ;;
    
    *)
        echo "Usage: $0 {train|predict|all|ab_test|features}"
        echo ""
        echo "Commands:"
        echo "  train    - Train CatBoost with 5-fold CV"
        echo "  predict  - Generate predictions on test set"
        echo "  all      - Run full pipeline (train + predict)"
        echo "  ab_test  - Compare clipping strategies"
        echo "  features - Run feature engineering only"
        exit 1
        ;;
esac

echo ""
echo "Done!"
