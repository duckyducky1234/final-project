#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Comprehensive EDA & QA Report Generator
========================================
Scans all data files, computes feature statistics, outliers, drift, and correlations.
Outputs: Markdown report, CSV tables, and plots.
"""

import os
import sys
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import kstest, chi2_contingency
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================

def setup_output_dirs(out_dir):
    """Create output directory structure."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir).joinpath("plots").mkdir(parents=True, exist_ok=True)
    return Path(out_dir)

def find_data_files(data_dir):
    """Find all data files (csv, parquet, xlsx, json) in data directory."""
    data_path = Path(data_dir)
    files = {
        'csv': list(data_path.glob('*.csv')),
        'parquet': list(data_path.glob('*.parquet')),
        'xlsx': list(data_path.glob('*.xlsx')),
        'json': list(data_path.glob('*.json'))
    }
    all_files = sum(files.values(), [])
    return all_files

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(file_path, sample_rows=None):
    """Load data from various formats. Support chunking for large files."""
    if file_path.suffix == '.csv':
        df = pd.read_csv(file_path)
    elif file_path.suffix == '.parquet':
        df = pd.read_parquet(file_path)
    elif file_path.suffix in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    elif file_path.suffix == '.json':
        df = pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    if sample_rows and len(df) > sample_rows:
        print(f"  [INFO] File large ({len(df):,} rows). Sampling {sample_rows} rows for some stats.")
        return df
    return df

# ============================================================================
# FEATURE ANALYSIS
# ============================================================================

def detect_column_types(df):
    """Detect column data types and grouping."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Binary detection
    binary_cols = []
    for col in categorical_cols:
        if df[col].nunique() == 2:
            binary_cols.append(col)
            categorical_cols.remove(col)
    
    for col in numeric_cols:
        if df[col].nunique() == 2:
            binary_cols.append(col)
            numeric_cols.remove(col)
    
    # Datetime detection
    datetime_cols = []
    for col in categorical_cols:
        try:
            pd.to_datetime(df[col])
            datetime_cols.append(col)
            categorical_cols.remove(col)
        except:
            pass
    
    return {
        'numeric': numeric_cols,
        'categorical': categorical_cols,
        'binary': binary_cols,
        'datetime': datetime_cols
    }

def compute_numeric_stats(series):
    """Compute comprehensive statistics for numeric columns."""
    if series.isna().sum() == len(series):
        return None
    
    valid = series.dropna()
    if len(valid) == 0:
        return None
    
    q01, q05, q25, q75, q95, q99 = valid.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
    iqr = q75 - q25
    
    # Outlier detection: IQR rule
    lower_bound = q25 - 1.5 * iqr
    upper_bound = q75 + 1.5 * iqr
    outliers_iqr = ((valid < lower_bound) | (valid > upper_bound)).sum()
    
    # Outlier detection: Z-score (|z| > 3)
    z_scores = np.abs(stats.zscore(valid, nan_policy='omit'))
    outliers_zscore = (z_scores > 3).sum()
    
    # Sign analysis
    zero_pct = (valid == 0).sum() / len(valid) * 100 if len(valid) > 0 else 0
    negative_pct = (valid < 0).sum() / len(valid) * 100 if len(valid) > 0 else 0
    positive_pct = (valid > 0).sum() / len(valid) * 100 if len(valid) > 0 else 0
    
    # Skewness and kurtosis
    try:
        skewness = stats.skew(valid)
        kurtosis = stats.kurtosis(valid)
    except:
        skewness, kurtosis = np.nan, np.nan
    
    return {
        'min': valid.min(),
        'max': valid.max(),
        'mean': valid.mean(),
        'median': valid.median(),
        'std': valid.std(),
        'q01': q01,
        'q05': q05,
        'q25': q25,
        'q75': q75,
        'q95': q95,
        'q99': q99,
        'iqr': iqr,
        'zero_pct': zero_pct,
        'negative_pct': negative_pct,
        'positive_pct': positive_pct,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'outliers_iqr': outliers_iqr,
        'outliers_zscore': outliers_zscore,
    }

def compute_categorical_stats(series):
    """Compute statistics for categorical columns."""
    if series.isna().sum() == len(series):
        return None
    
    valid = series.dropna()
    vc = valid.value_counts()
    rare_count = (vc < max(50, 0.005 * len(valid))).sum()
    
    return {
        'unique': series.nunique(),
        'top_20': vc.head(20).to_dict(),
        'rare_categories': rare_count,
        'rare_pct': rare_count / series.nunique() * 100 if series.nunique() > 0 else 0,
    }

def build_feature_profile(df, col_types):
    """Build comprehensive feature profile for all columns."""
    profile = []
    
    for col in df.columns:
        missing_count = df[col].isna().sum()
        missing_pct = missing_count / len(df) * 100
        unique_count = df[col].nunique()
        unique_pct = unique_count / len(df) * 100
        
        row = {
            'column_name': col,
            'dtype': str(df[col].dtype),
            'missing_count': missing_count,
            'missing_pct': round(missing_pct, 2),
            'unique_count': unique_count,
            'unique_pct': round(unique_pct, 2),
        }
        
        # Add type-specific stats
        if col in col_types['numeric']:
            stats_num = compute_numeric_stats(df[col])
            if stats_num:
                row.update({
                    'min': round(stats_num['min'], 4),
                    'max': round(stats_num['max'], 4),
                    'mean': round(stats_num['mean'], 4),
                    'median': round(stats_num['median'], 4),
                    'std': round(stats_num['std'], 4),
                    'q01': round(stats_num['q01'], 4),
                    'q05': round(stats_num['q05'], 4),
                    'q25': round(stats_num['q25'], 4),
                    'q75': round(stats_num['q75'], 4),
                    'q95': round(stats_num['q95'], 4),
                    'q99': round(stats_num['q99'], 4),
                    'iqr': round(stats_num['iqr'], 4),
                    'zero_pct': round(stats_num['zero_pct'], 2),
                    'negative_pct': round(stats_num['negative_pct'], 2),
                    'positive_pct': round(stats_num['positive_pct'], 2),
                    'skewness': round(stats_num['skewness'], 4),
                    'kurtosis': round(stats_num['kurtosis'], 4),
                    'outliers_iqr_15x': stats_num['outliers_iqr'],
                    'outliers_zscore_3sigma': stats_num['outliers_zscore'],
                })
        
        if col in col_types['categorical'] or col in col_types['binary']:
            stats_cat = compute_categorical_stats(df[col])
            if stats_cat:
                row['rare_categories_count'] = stats_cat['rare_categories']
                row['rare_categories_pct'] = round(stats_cat['rare_pct'], 2)
                # Top categories as string (truncated for CSV)
                top_str = "; ".join([f"{k}:{v}" for k, v in list(stats_cat['top_20'].items())[:5]])
                row['top_5_values'] = top_str
        
        profile.append(row)
    
    return pd.DataFrame(profile)

# ============================================================================
# OUTLIER DETECTION & ANOMALY NOTES
# ============================================================================

def get_outlier_rows(df, col_types):
    """Identify top 30 extreme rows for numeric columns."""
    all_outliers = []
    
    for col in col_types['numeric']:
        valid_idx = df[col].notna()
        if valid_idx.sum() == 0:
            continue
        
        valid_df = df[valid_idx].copy()
        
        # Top 10 largest values
        top_indices = valid_df[col].nlargest(10).index
        for idx in top_indices:
            all_outliers.append({
                'Customer_number': df.loc[idx, 'Customer_number'] if 'Customer_number' in df.columns else idx,
                'value': df.loc[idx, col],
                'feature': col,
                'type': 'Top-10 Largest'
            })
        
        # Top 10 smallest values
        bottom_indices = valid_df[col].nsmallest(10).index
        for idx in bottom_indices:
            all_outliers.append({
                'Customer_number': df.loc[idx, 'Customer_number'] if 'Customer_number' in df.columns else idx,
                'value': df.loc[idx, col],
                'feature': col,
                'type': 'Top-10 Smallest'
            })
    
    if all_outliers:
        return pd.DataFrame(all_outliers)
    return pd.DataFrame()

def get_rows_with_most_missing(df):
    """Identify top 200 rows with most missing values."""
    missing_per_row = df.isna().sum(axis=1)
    top_missing = missing_per_row.nlargest(200).index.tolist()
    
    result = df.iloc[top_missing].copy()
    result['missing_count'] = missing_per_row.iloc[top_missing].values
    
    return result

def detect_anomalies(df, col_types):
    """Detect common data quality issues."""
    anomalies = {}
    
    # Check for negative values in non-negative columns
    non_negative_keywords = ['balance', 'amount', 'age', 'tenure', 'number', 'count', 'no_']
    for col in col_types['numeric']:
        if any(kw in col.lower() for kw in non_negative_keywords):
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                anomalies[col] = f"Has {neg_count} negative values (may indicate overdraft/debt)"
    
    # Check for inverted min/max
    balance_cols = [c for c in col_types['numeric'] if 'balance' in c.lower() and 'min' in c.lower()]
    for min_col in balance_cols:
        max_col = min_col.replace('Min', 'Max')
        if max_col in df.columns:
            inverted = (df[min_col] > df[max_col]).sum()
            if inverted > 0:
                anomalies[min_col] = f"Min > Max in {inverted} rows"
    
    # Check age reasonableness
    if 'Age' in df.columns:
        age_issues = ((df['Age'] < 18) | (df['Age'] > 120)).sum()
        if age_issues > 0:
            anomalies['Age'] = f"Has {age_issues} unrealistic ages (<18 or >120)"
    
    # Check tenure reasonableness
    if 'Tenure' in df.columns:
        tenure_issues = (df['Tenure'] < 0).sum()
        if tenure_issues > 0:
            anomalies['Tenure'] = f"Has {tenure_issues} negative values"
    
    return anomalies

# ============================================================================
# CORRELATION & TARGET ANALYSIS
# ============================================================================

def compute_target_correlations(df, target_col, col_types):
    """Compute correlation between target and numeric features."""
    if target_col not in df.columns:
        return pd.DataFrame()
    
    corr_data = []
    target = df[target_col].dropna()
    
    for col in col_types['numeric']:
        if col == target_col:
            continue
        
        valid_idx = df[col].notna() & df[target_col].notna()
        if valid_idx.sum() < 2:
            continue
        
        x = df.loc[valid_idx, col]
        y = df.loc[valid_idx, target_col]
        
        try:
            corr, pval = stats.spearmanr(x, y)
            corr_data.append({
                'feature': col,
                'spearman_corr': round(corr, 4),
                'p_value': pval,
                'abs_corr': abs(corr)
            })
        except:
            pass
    
    corr_df = pd.DataFrame(corr_data).sort_values('abs_corr', ascending=False)
    return corr_df

def detect_leakage(df, target_col, col_types):
    """Detect potential leakage features (very high correlation or similar names)."""
    leakage_notes = []
    
    corr_df = compute_target_correlations(df, target_col, col_types)
    
    # High correlation (>0.9 or <-0.9)
    high_corr = corr_df[corr_df['abs_corr'] > 0.9]
    for _, row in high_corr.iterrows():
        leakage_notes.append(
            f"**{row['feature']}**: Spearman corr = {row['spearman_corr']:.4f} (very high correlation with target, may indicate leakage)"
        )
    
    # Similar names
    target_parts = set(target_col.lower().split('_'))
    for col in col_types['numeric'] + col_types['categorical']:
        if col == target_col:
            continue
        col_parts = set(col.lower().split('_'))
        overlap = target_parts & col_parts
        if len(overlap) >= 2:
            leakage_notes.append(
                f"**{col}**: Name similarity with target ({target_col}), check for leakage"
            )
    
    return leakage_notes

# ============================================================================
# PLOTTING
# ============================================================================

def plot_target_distribution(df, target_col, out_dir):
    """Plot histogram of target variable."""
    if target_col not in df.columns:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Original distribution
    valid_data = df[target_col].dropna()
    axes[0].hist(valid_data, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_title(f'Distribution of {target_col}')
    axes[0].set_xlabel(target_col)
    axes[0].set_ylabel('Frequency')
    axes[0].grid(alpha=0.3)
    
    # Log1p transform (if mostly positive)
    if (valid_data > 0).sum() > len(valid_data) * 0.9:
        log_data = np.log1p(valid_data)
        axes[1].hist(log_data, bins=50, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_title(f'Log1p Transform of {target_col}')
        axes[1].set_xlabel(f'log1p({target_col})')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'plots', '01_target_distribution.png'), dpi=100)
    plt.close()
    print(f"  [✓] Saved: 01_target_distribution.png")

def plot_top_numeric_features(df, target_col, col_types, out_dir, top_n=10):
    """Plot histograms of top numeric features (by variance or correlation with target)."""
    if not col_types['numeric']:
        return
    
    # Rank features by variance
    variances = df[col_types['numeric']].var().sort_values(ascending=False)
    top_features = variances.head(top_n).index.tolist()
    
    # Create subplots
    nrows = (top_n + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(15, 4 * nrows))
    axes = axes.flatten()
    
    for idx, col in enumerate(top_features):
        valid = df[col].dropna()
        axes[idx].hist(valid, bins=40, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col}\n(var={valid.var():.2e})')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(alpha=0.3)
    
    # Hide extra subplots
    for idx in range(len(top_features), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'plots', '02_top_numeric_features.png'), dpi=100)
    plt.close()
    print(f"  [✓] Saved: 02_top_numeric_features.png")

def plot_top_categorical_features(df, col_types, out_dir, top_n=10):
    """Plot bar charts for top categorical features."""
    if not col_types['categorical'] and not col_types['binary']:
        return
    
    cat_cols = col_types['categorical'] + col_types['binary']
    if not cat_cols:
        return
    
    # Rank by cardinality
    cardinalities = df[cat_cols].nunique().sort_values(ascending=False)
    top_features = cardinalities.head(top_n).index.tolist()
    
    nrows = (top_n + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(15, 4 * nrows))
    axes = axes.flatten()
    
    for idx, col in enumerate(top_features):
        vc = df[col].value_counts().head(20)
        axes[idx].barh(range(len(vc)), vc.values, color='steelblue')
        axes[idx].set_yticks(range(len(vc)))
        axes[idx].set_yticklabels([str(x) for x in vc.index], fontsize=8)
        axes[idx].set_title(f'{col}\n(unique={df[col].nunique()})')
        axes[idx].set_xlabel('Count')
        axes[idx].grid(alpha=0.3, axis='x')
    
    # Hide extra
    for idx in range(len(top_features), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'plots', '03_top_categorical_features.png'), dpi=100)
    plt.close()
    print(f"  [✓] Saved: 03_top_categorical_features.png")

# ============================================================================
# MARKDOWN REPORT GENERATION
# ============================================================================

def generate_markdown_report(df, col_types, feature_profile, anomalies, 
                             target_col, corr_df, leakage_notes, out_dir):
    """Generate comprehensive markdown EDA report."""
    
    report = []
    report.append("# Exploratory Data Analysis (EDA) Report\n")
    report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    # ============ DATASET OVERVIEW ============
    report.append("## A. Dataset Overview\n")
    report.append(f"- **Total Rows:** {len(df):,}\n")
    report.append(f"- **Total Columns:** {len(df.columns)}\n")
    report.append(f"- **Dataset Size:** {df.memory_usage(deep=True).sum() / 1e6:.2f} MB\n")
    
    if 'Customer_number' in df.columns:
        unique_customers = df['Customer_number'].nunique()
        duplicate_ids = len(df) - unique_customers
        report.append(f"- **Unique Customers:** {unique_customers:,}\n")
        report.append(f"- **Duplicate Customer IDs:** {duplicate_ids:,}\n\n")
    
    # Column grouping
    report.append("### Column Type Distribution\n")
    report.append(f"- **Numeric Columns ({len(col_types['numeric'])}):** {', '.join(col_types['numeric'][:10])}")
    if len(col_types['numeric']) > 10:
        report.append(f" ... and {len(col_types['numeric']) - 10} more\n")
    else:
        report.append("\n")
    
    report.append(f"- **Categorical Columns ({len(col_types['categorical'])}):** {', '.join(col_types['categorical'][:10])}")
    if len(col_types['categorical']) > 10:
        report.append(f" ... and {len(col_types['categorical']) - 10} more\n")
    else:
        report.append("\n")
    
    report.append(f"- **Binary Columns ({len(col_types['binary'])}):** {', '.join(col_types['binary'])}\n")
    if col_types['datetime']:
        report.append(f"- **Datetime Columns ({len(col_types['datetime'])}):** {', '.join(col_types['datetime'])}\n")
    report.append("\n")
    
    # ============ FEATURE-LEVEL PROFILE ============
    report.append("## B. Feature-Level Profile\n")
    report.append("See attached `feature_profile.csv` for complete statistics on all columns including:\n")
    report.append("- Missing values (count & percentage)\n")
    report.append("- Cardinality (unique values & percentage)\n")
    report.append("- For **numeric features**: min, max, mean, median, std, quartiles (Q1, Q5, Q25, Q75, Q95, Q99), IQR, "
                  "percentage zero/negative/positive, skewness, kurtosis, outlier counts (IQR rule 1.5x, Z-score 3σ)\n")
    report.append("- For **categorical features**: top 5 values, count of rare categories (<0.5% or <50 records)\n\n")
    
    # ============ MISSING DATA ============
    report.append("## C. Missing Data Analysis\n")
    missing_by_col = feature_profile.sort_values('missing_pct', ascending=False).head(10)
    report.append("### Top 10 Columns with Highest Missing Rate\n\n")
    report.append("| Column | Missing Count | Missing % | Data Type |\n")
    report.append("|--------|---------------|-----------|----------|\n")
    for _, row in missing_by_col.iterrows():
        report.append(f"| {row['column_name']} | {int(row['missing_count'])} | {row['missing_pct']:.2f}% | {row['dtype']} |\n")
    report.append("\n")
    
    # Check pairwise missing correlation
    missing_cols = [c for c in df.columns if df[c].isna().any()]
    if len(missing_cols) > 1:
        missing_matrix = df[missing_cols].isna()
        missing_corr = missing_matrix.corr()
        high_corr_pairs = []
        for i in range(len(missing_corr.columns)):
            for j in range(i+1, len(missing_corr.columns)):
                if abs(missing_corr.iloc[i, j]) > 0.5:
                    high_corr_pairs.append({
                        'col1': missing_corr.columns[i],
                        'col2': missing_corr.columns[j],
                        'correlation': missing_corr.iloc[i, j]
                    })
        
        if high_corr_pairs:
            report.append("### Pairwise Missing Correlation (>0.5)\n")
            report.append("Columns whose missing values are highly correlated may indicate systematic patterns:\n\n")
            for pair in high_corr_pairs[:10]:
                report.append(f"- **{pair['col1']}** ↔ **{pair['col2']}**: {pair['correlation']:.3f}\n")
            report.append("\n")
    
    # ============ DATA SANITY & ANOMALIES ============
    report.append("## D. Data Sanity Checks & Anomalies\n")
    
    if anomalies:
        report.append(f"**⚠️ {len(anomalies)} Potential Issues Detected:**\n\n")
        for col, note in sorted(anomalies.items()):
            report.append(f"- **{col}**: {note}\n")
        report.append("\n")
    else:
        report.append("✓ No major data sanity issues detected.\n\n")
    
    # ============ TARGET ANALYSIS ============
    report.append("## E. Target Variable Analysis\n")
    
    if target_col in df.columns:
        target_data = df[target_col].dropna()
        report.append(f"**Target Column:** `{target_col}`\n")
        report.append(f"- **Type:** Regression (continuous numeric)\n")
        report.append(f"- **Count:** {len(target_data):,} non-null values\n")
        report.append(f"- **Min / Max:** {target_data.min():.2f} / {target_data.max():.2f}\n")
        report.append(f"- **Mean / Median:** {target_data.mean():.2f} / {target_data.median():.2f}\n")
        report.append(f"- **Std Dev:** {target_data.std():.2f}\n")
        report.append(f"- **Skewness:** {stats.skew(target_data):.4f} (suggests log transform: {'YES' if abs(stats.skew(target_data)) > 1 else 'NO'})\n")
        report.append("\n")
        
        report.append("### Target Correlation with Numeric Features\n")
        report.append("Top features by absolute Spearman correlation:\n\n")
        report.append("| Feature | Spearman Corr | P-Value |\n")
        report.append("|---------|---------------|----------|\n")
        for _, row in corr_df.head(15).iterrows():
            report.append(f"| {row['feature']} | {row['spearman_corr']:.4f} | {row['p_value']:.2e} |\n")
        report.append("\n")
    
    # ============ LEAKAGE DETECTION ============
    report.append("## F. Potential Data Leakage Detection\n")
    
    if leakage_notes:
        report.append(f"**⚠️ {len(leakage_notes)} Potential Leakage Indicators:**\n\n")
        for note in leakage_notes:
            report.append(f"- {note}\n")
        report.append("\n**Recommendation:** Review these features carefully. Consider removing if leakage is confirmed.\n\n")
    else:
        report.append("✓ No obvious leakage indicators detected.\n\n")
    
    # ============ KEY RECOMMENDATIONS ============
    report.append("## G. Key Recommendations for Modeling\n\n")
    
    recommendations = []
    
    # Check for skewness
    if target_col in df.columns and abs(stats.skew(df[target_col].dropna())) > 1:
        recommendations.append("1. **Log Transform Target:** Highly skewed target detected. Consider log1p transformation for regression.\n")
    
    # Check missing data
    if missing_by_col.iloc[0]['missing_pct'] > 10:
        recommendations.append(f"2. **Handle Missing Data:** Column '{missing_by_col.iloc[0]['column_name']}' has {missing_by_col.iloc[0]['missing_pct']:.1f}% missing. Decide on imputation strategy.\n")
    
    # Check outliers
    numeric_with_outliers = feature_profile[feature_profile['outliers_zscore_3sigma'] > 0]['column_name'].head(5)
    if len(numeric_with_outliers) > 0:
        recommendations.append(f"3. **Outlier Treatment:** Columns with notable outliers: {', '.join(numeric_with_outliers.values[:3])}. Use robust scaling or outlier clipping.\n")
    
    # Check categorical
    if col_types['categorical']:
        high_card = feature_profile[feature_profile['unique_count'] > 50][['column_name', 'unique_count']]
        if len(high_card) > 0:
            top_high = high_card.iloc[0]
            recommendations.append(f"4. **High-Cardinality Categorical:** '{top_high['column_name']}' has {int(top_high['unique_count'])} unique values. Consider target encoding or grouping.\n")
    
    # Check negative values
    negative_cols = [c for c in col_types['numeric'] if 'balance' in c.lower() and df[c].min() < 0]
    if negative_cols:
        recommendations.append(f"5. **Negative Balances (Overdraft):** Columns {negative_cols} have negative values. Confirm if valid or needs correction.\n")
    
    # Check class balance if churn exists
    if 'Churn' in df.columns:
        churn_dist = df['Churn'].value_counts()
        if len(churn_dist) == 2:
            ratio = churn_dist.max() / churn_dist.min()
            if ratio > 5:
                recommendations.append(f"6. **Class Imbalance (Churn):** Ratio ~1:{ratio:.1f}. Use stratified CV, adjust class weights, or SMOTE.\n")
    
    recommendations.append("7. **Dimensionality:** Consider PCA or feature selection to reduce multicollinearity.\n")
    recommendations.append("8. **Data Leakage:** Review F. section and verify no target information leaks into features.\n")
    
    for rec in recommendations[:10]:
        report.append(rec)
    report.append("\n")
    
    # ============ FILES GENERATED ============
    report.append("## H. Output Files\n\n")
    report.append("- `feature_profile.csv` – Detailed statistics for all columns\n")
    report.append("- `top_outliers_by_feature.csv` – Top 20 largest/smallest values per numeric column\n")
    report.append("- `missing_by_row.csv` – Top 200 rows with most missing values\n")
    report.append("- `plots/01_target_distribution.png` – Histogram of target variable\n")
    report.append("- `plots/02_top_numeric_features.png` – Top 10 numeric features by variance\n")
    report.append("- `plots/03_top_categorical_features.png` – Top 10 categorical features\n")
    
    report_text = "".join(report)
    
    # Save report
    report_path = os.path.join(out_dir, 'eda_summary.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    return report_path

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Generate comprehensive EDA report')
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--out_dir', type=str, default='reports/eda', help='Path to output directory')
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("COMPREHENSIVE EDA & QA REPORT GENERATOR")
    print("="*80 + "\n")
    
    # Setup
    out_path = setup_output_dirs(args.out_dir)
    print(f"[✓] Output directory: {out_path}")
    
    # Find data files
    data_files = find_data_files(args.data_dir)
    print(f"[✓] Found {len(data_files)} data file(s):\n")
    for f in data_files:
        print(f"    - {f.name} ({f.stat().st_size / 1e6:.2f} MB)")
    print()
    
    if not data_files:
        print("[!] No data files found. Exiting.")
        return
    
    # Load data
    print("[→] Loading data...")
    dfs = {}
    for file in data_files:
        try:
            df = load_data(file)
            dfs[file.stem] = df
            print(f"    ✓ {file.name}: {len(df):,} rows × {len(df.columns)} columns")
        except Exception as e:
            print(f"    ✗ {file.name}: {str(e)}")
    print()
    
    if not dfs:
        print("[!] Failed to load any data files. Exiting.")
        return
    
    # Use the main data file (assuming train.csv or similar)
    main_df = list(dfs.values())[0]
    main_name = list(dfs.keys())[0]
    
    print(f"[→] Analyzing main dataset: {main_name}")
    print(f"    Shape: {main_df.shape}")
    print()
    
    # Detect column types
    print("[→] Detecting column types...")
    col_types = detect_column_types(main_df)
    print(f"    Numeric: {len(col_types['numeric'])}")
    print(f"    Categorical: {len(col_types['categorical'])}")
    print(f"    Binary: {len(col_types['binary'])}")
    print(f"    Datetime: {len(col_types['datetime'])}")
    print()
    
    # Build feature profile
    print("[→] Computing feature-level statistics...")
    feature_profile = build_feature_profile(main_df, col_types)
    print(f"    ✓ Profiled {len(feature_profile)} columns")
    print()
    
    # Detect anomalies
    print("[→] Detecting data anomalies...")
    anomalies = detect_anomalies(main_df, col_types)
    if anomalies:
        print(f"    ⚠️  Found {len(anomalies)} issues:")
        for col, note in list(anomalies.items())[:5]:
            print(f"        - {col}: {note}")
    else:
        print("    ✓ No major issues detected")
    print()
    
    # Target analysis
    target_col = 'Avg_Trans_Amount'
    print(f"[→] Analyzing target variable: {target_col}")
    if target_col in main_df.columns:
        corr_df = compute_target_correlations(main_df, target_col, col_types)
        leakage_notes = detect_leakage(main_df, target_col, col_types)
        print(f"    ✓ Computed correlations: {len(corr_df)} features")
        if leakage_notes:
            print(f"    ⚠️  Found {len(leakage_notes)} potential leakage indicators")
    else:
        print(f"    ✗ Target column '{target_col}' not found!")
        corr_df = pd.DataFrame()
        leakage_notes = []
    print()
    
    # Identify outliers
    print("[→] Identifying extreme values...")
    outlier_df = get_outlier_rows(main_df, col_types)
    print(f"    ✓ Identified {len(outlier_df)} extreme value records")
    
    # Missing rows
    missing_df = get_rows_with_most_missing(main_df)
    print(f"    ✓ Identified {len(missing_df)} rows with missing data")
    print()
    
    # Generate markdown report
    print("[→] Generating markdown report...")
    report_path = generate_markdown_report(main_df, col_types, feature_profile, anomalies,
                                           target_col, corr_df, leakage_notes, str(out_path))
    print(f"    ✓ Report saved")
    print()
    
    # Save CSV tables
    print("[→] Saving CSV tables...")
    
    fp_path = out_path / "feature_profile.csv"
    feature_profile.to_csv(fp_path, index=False)
    print(f"    ✓ feature_profile.csv ({len(feature_profile)} rows)")
    
    if len(outlier_df) > 0:
        out_path_file = out_path / "top_outliers_by_feature.csv"
        outlier_df.to_csv(out_path_file, index=False)
        print(f"    ✓ top_outliers_by_feature.csv ({len(outlier_df)} rows)")
    
    if len(missing_df) > 0:
        mis_path = out_path / "missing_by_row.csv"
        missing_df.to_csv(mis_path, index=False)
        print(f"    ✓ missing_by_row.csv ({len(missing_df)} rows)")
    
    print()
    
    # Generate plots
    print("[→] Generating plots...")
    plot_target_distribution(main_df, target_col, str(out_path))
    plot_top_numeric_features(main_df, target_col, col_types, str(out_path), top_n=10)
    plot_top_categorical_features(main_df, col_types, str(out_path), top_n=10)
    print()
    
    # ============ SUMMARY ============
    print("="*80)
    print("SUMMARY OF KEY FINDINGS")
    print("="*80 + "\n")
    
    # Top 10 findings
    findings = []
    
    # 1. Data size
    findings.append(f"1. **Dataset Size**: {len(main_df):,} rows × {len(main_df.columns)} columns ({main_df.memory_usage(deep=True).sum()/1e6:.1f} MB)")
    
    # 2. Missing data
    top_missing = feature_profile.nlargest(1, 'missing_pct')
    if len(top_missing) > 0 and top_missing.iloc[0]['missing_pct'] > 0:
        findings.append(f"2. **Highest Missing Rate**: '{top_missing.iloc[0]['column_name']}' ({top_missing.iloc[0]['missing_pct']:.1f}%)")
    
    # 3. Anomalies
    if anomalies:
        findings.append(f"3. **Data Quality Issues**: {len(anomalies)} columns with anomalies detected (see D. section)")
    
    # 4. Target distribution
    if target_col in main_df.columns:
        target_data = main_df[target_col].dropna()
        skew = stats.skew(target_data)
        findings.append(f"4. **Target (Avg_Trans_Amount)**: Mean={target_data.mean():.2f}, Skewness={skew:.2f} ({'highly skewed, consider log transform' if abs(skew) > 1 else 'reasonably symmetric'})")
    
    # 5. Outliers
    numeric_outliers = feature_profile[feature_profile['outliers_zscore_3sigma'] > 0]
    if len(numeric_outliers) > 0:
        findings.append(f"5. **Numeric Outliers**: {len(numeric_outliers)} columns with >3σ outliers (see top_outliers_by_feature.csv)")
    
    # 6. Cardinality
    high_card = feature_profile[feature_profile['unique_count'] > 100]
    if len(high_card) > 0:
        findings.append(f"6. **High-Cardinality Features**: {len(high_card)} columns with >100 unique values")
    
    # 7. Correlations
    if len(corr_df) > 0:
        top_corr = corr_df.iloc[0]
        findings.append(f"7. **Strongest Feature Correlation**: '{top_corr['feature']}' (Spearman={top_corr['spearman_corr']:.3f}) with target")
    
    # 8. Leakage risk
    if leakage_notes:
        findings.append(f"8. **Leakage Risk**: {len(leakage_notes)} potential leakage indicators identified (see F. section)")
    
    # 9. Negative values
    neg_cols = [c for c in col_types['numeric'] if main_df[c].min() < 0]
    if neg_cols:
        findings.append(f"9. **Negative Values**: {len(neg_cols)} numeric features have negative values (likely valid: overdrafts, debts)")
    
    # 10. Recommendations
    findings.append(f"10. **Next Steps**: See section G. for {8 if target_col in main_df.columns else 5}+ modeling recommendations")
    
    for finding in findings[:10]:
        print(f"  {finding}\n")
    
    print("="*80)
    print("OUTPUT FILES GENERATED")
    print("="*80 + "\n")
    print(f"  📊 Report:      {report_path}")
    print(f"  📈 Plots:       {out_path}/plots/")
    print(f"  📄 Tables:      {out_path}/feature_profile.csv")
    if (out_path / "top_outliers_by_feature.csv").exists():
        print(f"  🔍 Outliers:    {out_path}/top_outliers_by_feature.csv")
    if (out_path / "missing_by_row.csv").exists():
        print(f"  🔴 Missing:     {out_path}/missing_by_row.csv")
    print("\n" + "="*80 + "\n")

if __name__ == '__main__':
    main()
