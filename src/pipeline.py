"""
Demand Prediction Pipeline
===========================
Implements:
1. Data Fix Policy (swap Min/Max, flags, zero-account normalization, TD negative)
2. Feature Engineering (range/mid/signed_log/ratios, total_products, behavior ratios)
3. Leakage Tracks A/B/C
4. Target Transforms (none/log1p)
5. Cross-Validation with multiple models
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class Config:
    """Pipeline configuration"""
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    random_state: int = 42
    n_folds: int = 5
    
    # Columns
    id_col: str = "Customer_number"
    target_col: str = "Avg_Trans_Amount"
    
    # Binary columns
    binary_cols: List[str] = None
    
    # Count columns  
    count_cols: List[str] = None
    
    # Categorical columns
    categorical_cols: List[str] = None
    
    # Balance groups
    balance_groups: Dict = None
    
    def __post_init__(self):
        self.binary_cols = ['Client_gender', 'Staff', 'SMS', 'Churn']
        self.count_cols = ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan', 
                           'No_CC', 'No_DC', 'Type_Transactions', 'No_Activity_Name']
        self.categorical_cols = ['Verify_method', 'EB_register_channel']
        self.balance_groups = {
            'CurrentAccount': ('Min_CurrentAccount_Balance', 'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance'),
            'TermDeposit': ('Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance'),
            'Loan': ('Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance'),
        }
        self.group_count_map = {
            'CurrentAccount': 'No_CurrentAccount',
            'TermDeposit': 'No_TermDeposit',
            'Loan': 'No_Loan',
        }


CFG = Config()


# =============================================================================
# 1. DATA FIX POLICY
# =============================================================================

class DataFixPolicy:
    """Apply all data fix rules from DATA_FIX_POLICY.md"""
    
    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        self.medians = {}
        self.impute_values = {}
        self.is_fitted = False
        
    def fit(self, df: pd.DataFrame) -> 'DataFixPolicy':
        """Fit on training data to compute medians and impute values"""
        df = df.copy()
        
        # Compute medians for balance columns
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            for col in [min_col, avg_col, max_col]:
                if col in df.columns:
                    self.medians[col] = df[col].median()
        
        # Compute impute values for all columns
        for col in df.columns:
            if col in self.cfg.categorical_cols:
                mode = df[col].mode()
                self.impute_values[col] = mode[0] if len(mode) > 0 else 0
            elif df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                self.impute_values[col] = df[col].median()
                
        self.is_fitted = True
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all fix rules"""
        if not self.is_fitted:
            raise ValueError("Must call fit() before transform()")
            
        df = df.copy()
        
        # 0. Schema fix
        if 'Staff_VIB' in df.columns:
            df = df.rename(columns={'Staff_VIB': 'Staff'})
        
        # 2. Type casting
        for col in self.cfg.binary_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)
        
        for col in self.cfg.count_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)
        
        # 3.1 Age / Tenure
        df['age_out_of_range_flag'] = (df['Age'] < 18).astype(int)
        
        df['tenure_negative_fix_flag'] = (df['Tenure'] < 0).astype(int)
        df.loc[df['Tenure'] < 0, 'Tenure'] = 0
        
        df['tenure_age_violate_flag'] = (df['Tenure'] > df['Age'] - 18).astype(int)
        
        # 3.2 Balance Triples: Min/Max swap and Avg flags
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            # Rule 1: Swap Min/Max if inverted
            mask = df[min_col] > df[max_col]
            df[f'{group}_minmax_swapped_flag'] = mask.astype(int)
            df.loc[mask, [min_col, max_col]] = df.loc[mask, [max_col, min_col]].values
            
            # Rule 2: Flag Avg outside range
            mask = (df[avg_col] < df[min_col]) | (df[avg_col] > df[max_col])
            df[f'{group}_avg_outside_range_flag'] = mask.astype(int)
        
        # 3.3 Zero-account normalization
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            count_col = self.cfg.group_count_map[group]
            balance_cols = [min_col, avg_col, max_col]
            
            # Initialize flags
            df[f'{group}_imputed_from_zero_count_flag'] = 0
            df[f'{group}_balance_missing_flag'] = 0
            
            # Case 1: No_X == 0 → fill missing with 0
            zero_mask = df[count_col] == 0
            for col in balance_cols:
                fill_mask = zero_mask & df[col].isna()
                df.loc[fill_mask, f'{group}_imputed_from_zero_count_flag'] = 1
                df.loc[zero_mask, col] = df.loc[zero_mask, col].fillna(0)
            
            # Case 2: No_X > 0 → fill missing with median
            pos_mask = df[count_col] > 0
            for col in balance_cols:
                fill_mask = pos_mask & df[col].isna()
                df.loc[fill_mask, f'{group}_balance_missing_flag'] = 1
                if col in self.medians:
                    df.loc[pos_mask, col] = df.loc[pos_mask, col].fillna(self.medians[col])
        
        # 3.4 Negative values flags
        loan_cols = ['Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance']
        df['loan_negative_flag'] = (df[loan_cols] < 0).any(axis=1).astype(int)
        
        td_cols = ['Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance']
        df['td_negative_flag'] = (df[td_cols] < 0).any(axis=1).astype(int)
        
        # 4. General missing value imputation
        for col, val in self.impute_values.items():
            if col not in df.columns:
                continue
            if df[col].isna().any():
                df[f'{col}_missing'] = df[col].isna().astype(int)
                df[col] = df[col].fillna(val)
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

class FeatureEngineer:
    """Feature engineering: range/mid/signed_log/ratios, total_products, behavior ratios"""
    
    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        
    @staticmethod
    def signed_log(x: pd.Series) -> pd.Series:
        """Sign-preserving log transform: sign(x) * log1p(|x|)"""
        return np.sign(x) * np.log1p(np.abs(x))
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # =====================================================================
        # Balance Features: range, mid, signed_log
        # =====================================================================
        for group, (min_col, avg_col, max_col) in self.cfg.balance_groups.items():
            # Range = Max - Min
            df[f'{group}_range'] = df[max_col] - df[min_col]
            
            # Midpoint = (Max + Min) / 2
            df[f'{group}_mid'] = (df[max_col] + df[min_col]) / 2
            
            # Signed log transforms
            df[f'{group}_avg_slog'] = self.signed_log(df[avg_col])
            df[f'{group}_range_slog'] = self.signed_log(df[f'{group}_range'])
            
            # Ratio: Avg / Mid (with safe division)
            mid = df[f'{group}_mid']
            df[f'{group}_avg_to_mid_ratio'] = np.where(
                mid != 0, df[avg_col] / mid, 0
            )
            
            # Normalized position: (Avg - Min) / Range
            range_val = df[f'{group}_range']
            df[f'{group}_avg_position'] = np.where(
                range_val > 0, (df[avg_col] - df[min_col]) / range_val, 0.5
            )
        
        # =====================================================================
        # Total Products
        # =====================================================================
        product_cols = ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan', 'No_CC', 'No_DC']
        df['total_products'] = df[product_cols].sum(axis=1)
        
        # Binary: has any product
        df['has_current_account'] = (df['No_CurrentAccount'] > 0).astype(int)
        df['has_term_deposit'] = (df['No_TermDeposit'] > 0).astype(int)
        df['has_loan'] = (df['No_Loan'] > 0).astype(int)
        df['has_cc'] = (df['No_CC'] > 0).astype(int)
        df['has_dc'] = (df['No_DC'] > 0).astype(int)
        
        # =====================================================================
        # Behavior Ratios
        # =====================================================================
        # Trans per tenure year
        df['trans_per_tenure_year'] = np.where(
            df['Tenure'] > 0, df['Avg_Trans_no_month'] * 12 / df['Tenure'], df['Avg_Trans_no_month'] * 12
        )
        
        # Activity diversity ratio
        df['activity_diversity'] = np.where(
            df['Type_Transactions'] > 0, df['No_Activity_Name'] / df['Type_Transactions'], 0
        )
        
        # Age-based ratios
        df['tenure_to_age_ratio'] = np.where(
            df['Age'] > 0, df['Tenure'] / df['Age'], 0
        )
        
        # Total balance (signed log)
        df['total_balance'] = (
            df['Avg_CurrentAccount_Balance'] + 
            df['Avg_TermDeposit_Balance'] + 
            df['Avg_Loan_Balance']
        )
        df['total_balance_slog'] = self.signed_log(df['total_balance'])
        
        # Net savings = Current + TermDeposit - Loan
        df['net_savings'] = (
            df['Avg_CurrentAccount_Balance'] + 
            df['Avg_TermDeposit_Balance'] - 
            df['Avg_Loan_Balance']
        )
        df['net_savings_slog'] = self.signed_log(df['net_savings'])
        
        # Balance concentration
        total_abs = (
            np.abs(df['Avg_CurrentAccount_Balance']) + 
            np.abs(df['Avg_TermDeposit_Balance']) + 
            np.abs(df['Avg_Loan_Balance'])
        )
        df['current_balance_share'] = np.where(
            total_abs > 0, np.abs(df['Avg_CurrentAccount_Balance']) / total_abs, 0
        )
        df['td_balance_share'] = np.where(
            total_abs > 0, np.abs(df['Avg_TermDeposit_Balance']) / total_abs, 0
        )
        df['loan_balance_share'] = np.where(
            total_abs > 0, np.abs(df['Avg_Loan_Balance']) / total_abs, 0
        )
        
        return df


# =============================================================================
# 3. LEAKAGE TRACKS
# =============================================================================

class LeakageTracks:
    """
    Define feature sets based on leakage risk:
    - Track A (Conservative): Remove high-leakage columns
    - Track B (Moderate): Keep most features, remove only Avg_Trans_no_month
    - Track C (Aggressive): Use all features
    """
    
    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        
    def get_feature_sets(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Return feature column lists for each track"""
        
        # Exclude ID and target
        exclude_base = [self.cfg.id_col, self.cfg.target_col]
        
        # High leakage risk columns
        high_leakage = ['Avg_Trans_no_month']
        
        # Medium leakage risk (may overlap with target period)
        medium_leakage = ['Churn']
        
        all_cols = [c for c in df.columns if c not in exclude_base]
        
        tracks = {
            # Track A: Conservative - exclude high + medium leakage
            'A_conservative': [c for c in all_cols if c not in high_leakage + medium_leakage],
            
            # Track B: Moderate - exclude only high leakage
            'B_moderate': [c for c in all_cols if c not in high_leakage],
            
            # Track C: Aggressive - use all features
            'C_aggressive': all_cols,
        }
        
        return tracks


# =============================================================================
# 4. TARGET TRANSFORMS
# =============================================================================

class TargetTransforms:
    """Target variable transforms: none, log1p"""
    
    @staticmethod
    def none_transform(y: np.ndarray) -> np.ndarray:
        return y
    
    @staticmethod
    def none_inverse(y: np.ndarray) -> np.ndarray:
        return y
    
    @staticmethod
    def log1p_transform(y: np.ndarray) -> np.ndarray:
        return np.log1p(y)
    
    @staticmethod
    def log1p_inverse(y: np.ndarray) -> np.ndarray:
        return np.expm1(y)
    
    @classmethod
    def get_transforms(cls) -> Dict:
        return {
            'none': (cls.none_transform, cls.none_inverse),
            'log1p': (cls.log1p_transform, cls.log1p_inverse),
        }


# =============================================================================
# 5. MODELS
# =============================================================================

def get_models(random_state: int = 42) -> Dict:
    """Return dictionary of models to evaluate"""
    return {
        'Ridge': Ridge(alpha=1.0),
        'RF': RandomForestRegressor(
            n_estimators=100, 
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state
        ),
        'XGB': xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        ),
        'LGBM': lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        ),
    }


# =============================================================================
# 6. CROSS-VALIDATION
# =============================================================================

def cross_validate(
    X: pd.DataFrame,
    y: np.ndarray,
    model,
    transform_fn,
    inverse_fn,
    n_folds: int = 5,
    random_state: int = 42
) -> Dict:
    """
    Run k-fold cross-validation
    
    Returns:
        Dict with RMSE, MAE, and per-fold scores
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    oof_preds = np.zeros(len(y))
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Transform target
        y_train_t = transform_fn(y_train)
        
        # Clone model
        model_clone = model.__class__(**model.get_params())
        
        # Fit
        model_clone.fit(X_train, y_train_t)
        
        # Predict and inverse transform
        y_pred_t = model_clone.predict(X_val)
        y_pred = inverse_fn(y_pred_t)
        
        # Clip negative predictions
        y_pred = np.clip(y_pred, 0, None)
        
        oof_preds[val_idx] = y_pred
        
        # Fold RMSE
        fold_rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        fold_scores.append(fold_rmse)
    
    # Overall metrics
    rmse = np.sqrt(mean_squared_error(y, oof_preds))
    mae = mean_absolute_error(y, oof_preds)
    
    return {
        'rmse': rmse,
        'mae': mae,
        'fold_scores': fold_scores,
        'std': np.std(fold_scores),
        'oof_preds': oof_preds,
    }


# =============================================================================
# 7. MAIN PIPELINE
# =============================================================================

def run_pipeline(data_dir: str = "data", output_dir: str = "reports"):
    """Run full pipeline: fix → engineer → CV for all combinations"""
    
    print("=" * 70)
    print("DEMAND PREDICTION PIPELINE")
    print("=" * 70)
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # =========================================================================
    # Load Data
    # =========================================================================
    print("\n[1/6] Loading data...")
    train = pd.read_csv(data_dir / "train.csv")
    print(f"     Train shape: {train.shape}")
    
    # =========================================================================
    # Apply Data Fix Policy
    # =========================================================================
    print("\n[2/6] Applying Data Fix Policy...")
    fixer = DataFixPolicy()
    train_fixed = fixer.fit_transform(train)
    
    # Count flags
    flag_cols = [c for c in train_fixed.columns if c.endswith('_flag')]
    print(f"     Created {len(flag_cols)} flag columns")
    for col in flag_cols:
        count = train_fixed[col].sum()
        if count > 0:
            print(f"       - {col}: {count} rows ({count/len(train_fixed)*100:.2f}%)")
    
    # =========================================================================
    # Feature Engineering
    # =========================================================================
    print("\n[3/6] Feature Engineering...")
    engineer = FeatureEngineer()
    train_eng = engineer.transform(train_fixed)
    
    new_cols = set(train_eng.columns) - set(train_fixed.columns)
    print(f"     Created {len(new_cols)} new features")
    
    # =========================================================================
    # Define Leakage Tracks
    # =========================================================================
    print("\n[4/6] Defining Leakage Tracks...")
    tracks = LeakageTracks()
    feature_sets = tracks.get_feature_sets(train_eng)
    
    for track_name, cols in feature_sets.items():
        print(f"     {track_name}: {len(cols)} features")
    
    # =========================================================================
    # Get Target
    # =========================================================================
    y = train_eng[CFG.target_col].values
    print(f"\n     Target: min={y.min():.0f}, max={y.max():.0f}, mean={y.mean():.0f}")
    
    # =========================================================================
    # Cross-Validation Grid
    # =========================================================================
    print("\n[5/6] Running Cross-Validation Grid...")
    print("     (Track × Transform × Model)")
    
    models = get_models(CFG.random_state)
    transforms = TargetTransforms.get_transforms()
    
    results = []
    
    total = len(feature_sets) * len(transforms) * len(models)
    current = 0
    
    for track_name, feature_cols in feature_sets.items():
        X = train_eng[feature_cols].copy()
        
        # Handle any remaining NaN
        X = X.fillna(0)
        
        for transform_name, (transform_fn, inverse_fn) in transforms.items():
            for model_name, model in models.items():
                current += 1
                print(f"     [{current}/{total}] {track_name} + {transform_name} + {model_name}...", end=" ")
                
                try:
                    cv_result = cross_validate(
                        X, y, model, 
                        transform_fn, inverse_fn,
                        n_folds=CFG.n_folds,
                        random_state=CFG.random_state
                    )
                    
                    results.append({
                        'track': track_name,
                        'transform': transform_name,
                        'model': model_name,
                        'rmse': cv_result['rmse'],
                        'mae': cv_result['mae'],
                        'std': cv_result['std'],
                        'n_features': len(feature_cols),
                    })
                    
                    print(f"RMSE={cv_result['rmse']:,.0f} ± {cv_result['std']:,.0f}")
                    
                except Exception as e:
                    print(f"ERROR: {e}")
                    results.append({
                        'track': track_name,
                        'transform': transform_name,
                        'model': model_name,
                        'rmse': np.nan,
                        'mae': np.nan,
                        'std': np.nan,
                        'n_features': len(feature_cols),
                    })
    
    # =========================================================================
    # Results Summary
    # =========================================================================
    print("\n[6/6] Generating Results Summary...")
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('rmse')
    
    # Save to CSV
    results_df.to_csv(output_dir / "cv_results.csv", index=False)
    
    # Print table
    print("\n" + "=" * 90)
    print("CROSS-VALIDATION RESULTS (sorted by RMSE)")
    print("=" * 90)
    print(f"{'Rank':<6}{'Track':<18}{'Transform':<12}{'Model':<10}{'RMSE':>14}{'MAE':>14}{'Std':>12}{'#Feat':>8}")
    print("-" * 90)
    
    for i, row in results_df.head(20).iterrows():
        rank = results_df.index.get_loc(i) + 1
        print(f"{rank:<6}{row['track']:<18}{row['transform']:<12}{row['model']:<10}"
              f"{row['rmse']:>14,.0f}{row['mae']:>14,.0f}{row['std']:>12,.0f}{row['n_features']:>8}")
    
    # Best result
    best = results_df.iloc[0]
    print("\n" + "=" * 90)
    print("🏆 BEST CONFIGURATION")
    print("=" * 90)
    print(f"   Track:     {best['track']}")
    print(f"   Transform: {best['transform']}")
    print(f"   Model:     {best['model']}")
    print(f"   RMSE:      {best['rmse']:,.0f} VND")
    print(f"   MAE:       {best['mae']:,.0f} VND")
    print(f"   Std:       {best['std']:,.0f}")
    print(f"   Features:  {best['n_features']}")
    
    # Save best config
    best_config = {
        'track': best['track'],
        'transform': best['transform'],
        'model': best['model'],
        'rmse': best['rmse'],
        'mae': best['mae'],
        'n_features': int(best['n_features']),
    }
    
    # Generate report
    with open(output_dir / "cv_summary.md", 'w', encoding='utf-8') as f:
        f.write("# Cross-Validation Summary\n\n")
        f.write(f"**Date:** 2026-01-17\n\n")
        f.write(f"**Total Combinations:** {total}\n\n")
        
        f.write("## Best Configuration\n\n")
        f.write(f"| Attribute | Value |\n")
        f.write(f"|-----------|-------|\n")
        f.write(f"| Track | {best['track']} |\n")
        f.write(f"| Transform | {best['transform']} |\n")
        f.write(f"| Model | {best['model']} |\n")
        f.write(f"| RMSE | {best['rmse']:,.0f} VND |\n")
        f.write(f"| MAE | {best['mae']:,.0f} VND |\n")
        f.write(f"| Features | {best['n_features']} |\n\n")
        
        f.write("## Top 10 Results\n\n")
        f.write("| Rank | Track | Transform | Model | RMSE | MAE |\n")
        f.write("|------|-------|-----------|-------|------|-----|\n")
        for i, row in results_df.head(10).iterrows():
            rank = results_df.index.get_loc(i) + 1
            f.write(f"| {rank} | {row['track']} | {row['transform']} | {row['model']} | "
                    f"{row['rmse']:,.0f} | {row['mae']:,.0f} |\n")
        
        f.write("\n## By Track (Best per Track)\n\n")
        f.write("| Track | Best Model | Transform | RMSE | MAE |\n")
        f.write("|-------|------------|-----------|------|-----|\n")
        for track in ['A_conservative', 'B_moderate', 'C_aggressive']:
            track_best = results_df[results_df['track'] == track].iloc[0]
            f.write(f"| {track} | {track_best['model']} | {track_best['transform']} | "
                    f"{track_best['rmse']:,.0f} | {track_best['mae']:,.0f} |\n")
        
        f.write("\n## By Model (Best per Model)\n\n")
        f.write("| Model | Best Track | Transform | RMSE | MAE |\n")
        f.write("|-------|------------|-----------|------|-----|\n")
        for model_name in models.keys():
            model_best = results_df[results_df['model'] == model_name].iloc[0]
            f.write(f"| {model_name} | {model_best['track']} | {model_best['transform']} | "
                    f"{model_best['rmse']:,.0f} | {model_best['mae']:,.0f} |\n")
    
    print(f"\n📁 Results saved to:")
    print(f"   - {output_dir / 'cv_results.csv'}")
    print(f"   - {output_dir / 'cv_summary.md'}")
    
    return results_df, best_config


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results_df, best_config = run_pipeline()
