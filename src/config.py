"""
Configuration for Datastorm 2025 Pipeline
==========================================
Target: Avg_Trans_Amount (regression)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any

@dataclass
class DataConfig:
    """Data configuration"""
    train_path: Path = Path('data/train.csv')
    test_path: Path = Path('example/input/test.csv')
    sample_submission_path: Path = Path('example/output/sample_submission.csv')
    
    target_col: str = 'Avg_Trans_Amount'
    id_col: str = 'Customer_number'
    
    # Columns to drop (not in test or leaky)
    drop_cols: List[str] = field(default_factory=lambda: ['Staff'])
    
    # Categorical columns (will be detected automatically if empty)
    categorical_cols: List[str] = field(default_factory=list)
    
    # Categorical threshold: int columns with nunique <= this are treated as categorical
    cat_nunique_threshold: int = 20
    
    # Balance prefixes
    balance_prefixes: List[str] = field(default_factory=lambda: ['CurrentAccount', 'TermDeposit', 'Loan'])


@dataclass
class CatBoostConfig:
    """CatBoost hyperparameters"""
    depth: int = 8
    learning_rate: float = 0.05
    iterations: int = 20000
    loss_function: str = 'RMSE'
    eval_metric: str = 'RMSE'
    random_seed: int = 42
    l2_leaf_reg: float = 3.0
    subsample: float = 0.8
    rsm: float = 0.8  # Random subspace method (column sampling)
    early_stopping_rounds: int = 200
    use_best_model: bool = True
    verbose: int = 200
    allow_writing_files: bool = False
    task_type: str = 'CPU'  # or 'GPU'
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'depth': self.depth,
            'learning_rate': self.learning_rate,
            'iterations': self.iterations,
            'loss_function': self.loss_function,
            'eval_metric': self.eval_metric,
            'random_seed': self.random_seed,
            'l2_leaf_reg': self.l2_leaf_reg,
            'subsample': self.subsample,
            'rsm': self.rsm,
            'early_stopping_rounds': self.early_stopping_rounds,
            'use_best_model': self.use_best_model,
            'verbose': self.verbose,
            'allow_writing_files': self.allow_writing_files,
            'task_type': self.task_type,
        }


@dataclass
class TrainConfig:
    """Training configuration"""
    n_folds: int = 5
    shuffle: bool = True
    random_state: int = 42
    
    # Target transform
    use_log_target: bool = True  # log1p(y) since target >= 0
    
    # Output paths
    output_dir: Path = Path('outputs')
    model_dir: Path = Path('outputs/models')
    oof_dir: Path = Path('outputs/oof')
    submission_dir: Path = Path('outputs/submissions')
    report_dir: Path = Path('outputs/reports')
    cache_dir: Path = Path('outputs/cache')
    
    def ensure_dirs(self):
        """Create output directories if they don't exist"""
        for d in [self.output_dir, self.model_dir, self.oof_dir, 
                  self.submission_dir, self.report_dir, self.cache_dir]:
            d.mkdir(parents=True, exist_ok=True)


# Default configurations
DATA_CFG = DataConfig()
CATBOOST_CFG = CatBoostConfig()
TRAIN_CFG = TrainConfig()
