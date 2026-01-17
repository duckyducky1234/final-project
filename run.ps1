# Datastorm 2025 - Run Script (Windows PowerShell)
# =============================================================================
# Usage:
#   .\run.ps1 train      # Train with 5-fold CV
#   .\run.ps1 predict    # Predict on test set
#   .\run.ps1 all        # Train + Predict
#   .\run.ps1 ab_test    # Run A/B test
# =============================================================================

param(
    [Parameter(Position=0)]
    [ValidateSet("train", "predict", "all", "ab_test", "features", "help")]
    [string]$Command = "help"
)

$DATA_DIR = "data"
$OUT_DIR = "outputs"
$CV_FOLDS = 5
$MODEL = "catboost"

switch ($Command) {
    "train" {
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Training with $CV_FOLDS-fold CV..." -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan
        python -m src.train --data_dir $DATA_DIR --out_dir $OUT_DIR --model $MODEL --cv $CV_FOLDS
    }
    
    "predict" {
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Predicting on test set..." -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan
        python -m src.predict --data_dir $DATA_DIR --out_dir $OUT_DIR --model $MODEL
    }
    
    "all" {
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Full Pipeline: Train + Predict" -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan
        python -m src.train --data_dir $DATA_DIR --out_dir $OUT_DIR --model $MODEL --cv $CV_FOLDS
        python -m src.predict --data_dir $DATA_DIR --out_dir $OUT_DIR --model $MODEL
        
        Write-Host ""
        Write-Host "==========================================" -ForegroundColor Green
        Write-Host "COMPLETE!" -ForegroundColor Green
        Write-Host "Submission: $OUT_DIR/submissions/submission_catboost.csv" -ForegroundColor Green
        Write-Host "==========================================" -ForegroundColor Green
    }
    
    "ab_test" {
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Running A/B Test..." -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan
        python -m src.ab_test --data_dir $DATA_DIR --out_dir $OUT_DIR
    }
    
    "features" {
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Feature Engineering Only..." -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan
        python -m src.features
    }
    
    default {
        Write-Host "Datastorm 2025 Pipeline" -ForegroundColor Yellow
        Write-Host "=======================" -ForegroundColor Yellow
        Write-Host ""
        Write-Host "Usage: .\run.ps1 <command>" -ForegroundColor White
        Write-Host ""
        Write-Host "Commands:" -ForegroundColor White
        Write-Host "  train     - Train CatBoost with 5-fold CV" -ForegroundColor Gray
        Write-Host "  predict   - Generate predictions on test set" -ForegroundColor Gray
        Write-Host "  all       - Run full pipeline (train + predict)" -ForegroundColor Gray
        Write-Host "  ab_test   - Compare clipping strategies" -ForegroundColor Gray
        Write-Host "  features  - Run feature engineering only" -ForegroundColor Gray
        Write-Host ""
    }
}
