# =============================================================================
# Datastorm 2025 - Makefile
# =============================================================================
# Usage:
#   make train       # Train with 5-fold CV
#   make predict     # Predict on test set
#   make all         # Train + Predict
#   make ab_test     # Run A/B test
#   make clean       # Remove cache and outputs
# =============================================================================

PYTHON = python
DATA_DIR = data
OUT_DIR = outputs
CV_FOLDS = 5
MODEL = catboost

.PHONY: all train predict ab_test features clean help

help:
	@echo "Datastorm 2025 Pipeline"
	@echo "======================="
	@echo ""
	@echo "Commands:"
	@echo "  make train       Train CatBoost with 5-fold CV"
	@echo "  make predict     Generate predictions on test set"
	@echo "  make all         Run full pipeline (train + predict)"
	@echo "  make ab_test     Compare clipping strategies"
	@echo "  make features    Run feature engineering only"
	@echo "  make clean       Remove cache and outputs"
	@echo ""

train:
	@echo "=========================================="
	@echo "Training with $(CV_FOLDS)-fold CV..."
	@echo "=========================================="
	$(PYTHON) -m src.train --data_dir $(DATA_DIR) --out_dir $(OUT_DIR) --model $(MODEL) --cv $(CV_FOLDS)

predict:
	@echo "=========================================="
	@echo "Predicting on test set..."
	@echo "=========================================="
	$(PYTHON) -m src.predict --data_dir $(DATA_DIR) --out_dir $(OUT_DIR) --model $(MODEL)

all: train predict
	@echo "=========================================="
	@echo "Full Pipeline Complete!"
	@echo "=========================================="
	@echo "Submission: $(OUT_DIR)/submissions/submission_catboost.csv"

ab_test:
	@echo "=========================================="
	@echo "Running A/B Test..."
	@echo "=========================================="
	$(PYTHON) -m src.ab_test --data_dir $(DATA_DIR) --out_dir $(OUT_DIR)

features:
	@echo "=========================================="
	@echo "Feature Engineering Only..."
	@echo "=========================================="
	$(PYTHON) -m src.features

clean:
	@echo "Cleaning outputs..."
	rm -rf $(OUT_DIR)/cache/*.parquet
	rm -rf $(OUT_DIR)/models/*.cbm
	rm -rf $(OUT_DIR)/oof/*.csv
	rm -rf $(OUT_DIR)/submissions/*.csv
	@echo "Done!"

# Windows alternative
clean-win:
	@echo "Cleaning outputs (Windows)..."
	powershell -Command "Remove-Item -Path '$(OUT_DIR)/cache/*.parquet' -Force -ErrorAction SilentlyContinue"
	powershell -Command "Remove-Item -Path '$(OUT_DIR)/models/*.cbm' -Force -ErrorAction SilentlyContinue"
	@echo "Done!"
