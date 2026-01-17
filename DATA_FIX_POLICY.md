# Data Fix Policy (Executable Rules)

**Dataset:** Demand Prediction (Banking Transaction Amount)  
**Competition:** Datastorm 2025  
**Version:** 1.0  
**Last Updated:** 2026-01-17

---

## 0. Naming / Schema

| Rule | Action |
|------|--------|
| Column rename (test only) | `Staff_VIB` → `Staff` |
| Column order | Ensure consistency only at final submission stage (model uses column names) |

```python
# Apply to test data only
if 'Staff_VIB' in test.columns:
    test = test.rename(columns={'Staff_VIB': 'Staff'})
```

---

## 1. ID Column

| Column | Action |
|--------|--------|
| `Customer_number` | Keep for join/submission, **EXCLUDE from features** |

```python
ID_COL = 'Customer_number'
FEATURE_COLS = [c for c in train.columns if c not in [ID_COL, TARGET_COL]]
```

---

## 2. Type Casting

| Type | Columns | Cast To |
|------|---------|---------|
| **Binary** | `Client_gender`, `Staff`, `SMS`, `Churn` | `int` {0, 1} |
| **Count** | `No_CurrentAccount`, `No_TermDeposit`, `No_Loan`, `No_CC`, `No_DC`, `Type_Transactions`, `No_Activity_Name` | `int` (non-negative) |
| **Others** | All remaining numeric columns | `float` |

```python
BINARY_COLS = ['Client_gender', 'Staff', 'SMS', 'Churn']
COUNT_COLS = ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan', 
              'No_CC', 'No_DC', 'Type_Transactions', 'No_Activity_Name']

for col in BINARY_COLS:
    df[col] = df[col].astype(int)

for col in COUNT_COLS:
    df[col] = df[col].fillna(0).astype(int)
```

---

## 3. Logical Constraints & Fixes

### 3.1 Age / Tenure

| Constraint | Condition | Action | Flag Column |
|------------|-----------|--------|-------------|
| Age minimum | `Age < 18` | Keep value | `age_out_of_range_flag` |
| Tenure minimum | `Tenure < 0` | Set to 0 | `tenure_negative_fix_flag` |
| Tenure vs Age | `Tenure > Age - 18` | Keep value | `tenure_age_violate_flag` |

```python
# Age flag (no fix, just flag)
df['age_out_of_range_flag'] = (df['Age'] < 18).astype(int)

# Tenure negative fix
df['tenure_negative_fix_flag'] = (df['Tenure'] < 0).astype(int)
df.loc[df['Tenure'] < 0, 'Tenure'] = 0

# Tenure vs Age flag (no fix)
df['tenure_age_violate_flag'] = (df['Tenure'] > df['Age'] - 18).astype(int)
```

---

### 3.2 Balance Triples: Min/Avg/Max

**Applies to each group:**

| Group | Min Column | Avg Column | Max Column |
|-------|------------|------------|------------|
| CurrentAccount | `Min_CurrentAccount_Balance` | `Avg_CurrentAccount_Balance` | `Max_CurrentAccount_Balance` |
| TermDeposit | `Min_TermDeposit_Balance` | `Avg_TermDeposit_Balance` | `Max_TermDeposit_Balance` |
| Loan | `Min_Loan_Balance` | `Avg_Loan_Balance` | `Max_Loan_Balance` |

#### Rule 1: Min > Max Swap

| Condition | Action | Flag Column |
|-----------|--------|-------------|
| `Min > Max` | Swap Min and Max | `{group}_minmax_swapped_flag` |

```python
BALANCE_GROUPS = {
    'CurrentAccount': ('Min_CurrentAccount_Balance', 'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance'),
    'TermDeposit': ('Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance'),
    'Loan': ('Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance'),
}

for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
    # Flag and swap Min > Max
    mask = df[min_col] > df[max_col]
    df[f'{group}_minmax_swapped_flag'] = mask.astype(int)
    df.loc[mask, [min_col, max_col]] = df.loc[mask, [max_col, min_col]].values
```

#### Rule 2: Avg Outside Range

| Condition | Action | Flag Column |
|-----------|--------|-------------|
| `Avg < Min` or `Avg > Max` | Keep Avg raw (default) | `{group}_avg_outside_range_flag` |

```python
for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
    mask = (df[avg_col] < df[min_col]) | (df[avg_col] > df[max_col])
    df[f'{group}_avg_outside_range_flag'] = mask.astype(int)
    
    # EXPERIMENTAL: clip Avg into [Min, Max]
    # df.loc[mask, avg_col] = df.loc[mask, avg_col].clip(
    #     lower=df.loc[mask, min_col], 
    #     upper=df.loc[mask, max_col]
    # )
```

---

### 3.3 Zero-Account Normalization

**For each group with count column `No_X`:**

| Condition | Action | Flag Column |
|-----------|--------|-------------|
| `No_X == 0` and balance missing | Fill with 0 | `{group}_imputed_from_zero_count_flag` |
| `No_X > 0` and balance missing | Impute median (train) | `{group}_balance_missing_flag` |

```python
GROUP_COUNT_MAP = {
    'CurrentAccount': 'No_CurrentAccount',
    'TermDeposit': 'No_TermDeposit',
    'Loan': 'No_Loan',
}

# Compute medians from train (fit phase)
MEDIANS = {}
for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
    for col in [min_col, avg_col, max_col]:
        MEDIANS[col] = train[col].median()

def apply_zero_account_normalization(df, is_train=True):
    for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
        count_col = GROUP_COUNT_MAP[group]
        balance_cols = [min_col, avg_col, max_col]
        
        # Case 1: No_X == 0 → fill missing with 0
        zero_count_mask = df[count_col] == 0
        any_missing = df.loc[zero_count_mask, balance_cols].isna().any(axis=1)
        df[f'{group}_imputed_from_zero_count_flag'] = 0
        df.loc[zero_count_mask & any_missing.reindex(df.index, fill_value=False), 
               f'{group}_imputed_from_zero_count_flag'] = 1
        df.loc[zero_count_mask, balance_cols] = df.loc[zero_count_mask, balance_cols].fillna(0)
        
        # Case 2: No_X > 0 → fill missing with median
        pos_count_mask = df[count_col] > 0
        any_missing = df.loc[pos_count_mask, balance_cols].isna().any(axis=1)
        df[f'{group}_balance_missing_flag'] = 0
        df.loc[pos_count_mask & any_missing.reindex(df.index, fill_value=False),
               f'{group}_balance_missing_flag'] = 1
        for col in balance_cols:
            df.loc[pos_count_mask, col] = df.loc[pos_count_mask, col].fillna(MEDIANS[col])
    
    return df
```

---

### 3.4 Negative Values Policy

| Group | Policy | Flag Column |
|-------|--------|-------------|
| **CurrentAccount** | Negative **allowed** | (no flag) |
| **Loan** | Negative **allowed** (valid) | `loan_negative_flag` |
| **TermDeposit** | Negative **suspicious** | `td_negative_flag` |

```python
# Loan negative flag
loan_cols = ['Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance']
df['loan_negative_flag'] = (df[loan_cols] < 0).any(axis=1).astype(int)

# TermDeposit negative flag
td_cols = ['Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance']
df['td_negative_flag'] = (df[td_cols] < 0).any(axis=1).astype(int)

# EXPERIMENTAL: clip TermDeposit at 0
# for col in td_cols:
#     df[col] = df[col].clip(lower=0)
```

---

## 4. Missing Value Imputation (General)

| Type | Strategy | Missing Indicator |
|------|----------|-------------------|
| **Numeric** | Median | Create `{col}_missing` if missing% > 0 |
| **Categorical** | Most frequent | Create `{col}_missing` if missing% > 0 |

**Categorical columns:** `Verify_method`, `EB_register_channel`

```python
CATEGORICAL_COLS = ['Verify_method', 'EB_register_channel']

# Fit on train
IMPUTE_VALUES = {}
for col in train.columns:
    if col in CATEGORICAL_COLS:
        IMPUTE_VALUES[col] = train[col].mode()[0]
    elif train[col].dtype in ['float64', 'int64']:
        IMPUTE_VALUES[col] = train[col].median()

def impute_missing(df, impute_values):
    for col, val in impute_values.items():
        if col not in df.columns:
            continue
        missing_pct = df[col].isna().mean()
        if missing_pct > 0:
            df[f'{col}_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna(val)
    return df
```

---

## 5. Output Artifacts

After applying all fixes, export:

| Artifact | Path | Content |
|----------|------|---------|
| Constraints Report | `reports/constraints_report.md` | Counts & examples for each rule |
| Fix Summary | `reports/fix_summary.csv` | How many rows changed per rule |

```python
def generate_fix_summary(df, output_dir='reports'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    FLAG_COLS = [c for c in df.columns if c.endswith('_flag')]
    
    # Fix summary CSV
    summary = []
    for flag_col in FLAG_COLS:
        count = df[flag_col].sum()
        pct = df[flag_col].mean() * 100
        summary.append({
            'rule': flag_col.replace('_flag', ''),
            'rows_affected': count,
            'pct_affected': f'{pct:.2f}%'
        })
    
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(f'{output_dir}/fix_summary.csv', index=False)
    
    # Constraints report MD
    with open(f'{output_dir}/constraints_report.md', 'w') as f:
        f.write('# Constraints Report\n\n')
        f.write(f'**Total Rows:** {len(df)}\n\n')
        f.write('| Rule | Rows Affected | % |\n')
        f.write('|------|---------------|---|\n')
        for _, row in summary_df.iterrows():
            f.write(f"| {row['rule']} | {row['rows_affected']} | {row['pct_affected']} |\n")
    
    return summary_df
```

---

## Complete Pipeline

```python
import pandas as pd
import numpy as np

def apply_data_fix_policy(df, is_train=True, medians=None, impute_values=None):
    """
    Apply all data fix rules.
    
    Args:
        df: DataFrame to process
        is_train: If True, compute medians/modes from this data
        medians: Pre-computed medians (for test data)
        impute_values: Pre-computed impute values (for test data)
    
    Returns:
        df: Processed DataFrame
        medians: Computed medians (if is_train)
        impute_values: Computed impute values (if is_train)
    """
    df = df.copy()
    
    # ============================================================
    # 0. Schema fixes
    # ============================================================
    if 'Staff_VIB' in df.columns:
        df = df.rename(columns={'Staff_VIB': 'Staff'})
    
    # ============================================================
    # 2. Type casting
    # ============================================================
    BINARY_COLS = ['Client_gender', 'Staff', 'SMS', 'Churn']
    COUNT_COLS = ['No_CurrentAccount', 'No_TermDeposit', 'No_Loan', 
                  'No_CC', 'No_DC', 'Type_Transactions', 'No_Activity_Name']
    
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    
    for col in COUNT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    
    # ============================================================
    # 3.1 Age / Tenure
    # ============================================================
    df['age_out_of_range_flag'] = (df['Age'] < 18).astype(int)
    
    df['tenure_negative_fix_flag'] = (df['Tenure'] < 0).astype(int)
    df.loc[df['Tenure'] < 0, 'Tenure'] = 0
    
    df['tenure_age_violate_flag'] = (df['Tenure'] > df['Age'] - 18).astype(int)
    
    # ============================================================
    # 3.2 Balance Triples
    # ============================================================
    BALANCE_GROUPS = {
        'CurrentAccount': ('Min_CurrentAccount_Balance', 'Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance'),
        'TermDeposit': ('Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance'),
        'Loan': ('Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance'),
    }
    
    for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
        # Rule 1: Swap Min/Max if inverted
        mask = df[min_col] > df[max_col]
        df[f'{group}_minmax_swapped_flag'] = mask.astype(int)
        df.loc[mask, [min_col, max_col]] = df.loc[mask, [max_col, min_col]].values
        
        # Rule 2: Flag Avg outside range
        mask = (df[avg_col] < df[min_col]) | (df[avg_col] > df[max_col])
        df[f'{group}_avg_outside_range_flag'] = mask.astype(int)
    
    # ============================================================
    # 3.3 Zero-account normalization
    # ============================================================
    GROUP_COUNT_MAP = {
        'CurrentAccount': 'No_CurrentAccount',
        'TermDeposit': 'No_TermDeposit',
        'Loan': 'No_Loan',
    }
    
    # Compute medians if training
    if is_train:
        medians = {}
        for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
            for col in [min_col, avg_col, max_col]:
                medians[col] = df[col].median()
    
    for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
        count_col = GROUP_COUNT_MAP[group]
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
            df.loc[pos_mask, col] = df.loc[pos_mask, col].fillna(medians[col])
    
    # ============================================================
    # 3.4 Negative values flags
    # ============================================================
    loan_cols = ['Min_Loan_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance']
    df['loan_negative_flag'] = (df[loan_cols] < 0).any(axis=1).astype(int)
    
    td_cols = ['Min_TermDeposit_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance']
    df['td_negative_flag'] = (df[td_cols] < 0).any(axis=1).astype(int)
    
    # ============================================================
    # 4. General missing value imputation
    # ============================================================
    CATEGORICAL_COLS = ['Verify_method', 'EB_register_channel']
    
    if is_train:
        impute_values = {}
        for col in df.columns:
            if col in CATEGORICAL_COLS:
                impute_values[col] = df[col].mode()[0] if not df[col].mode().empty else 0
            elif df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                impute_values[col] = df[col].median()
    
    for col, val in impute_values.items():
        if col not in df.columns:
            continue
        if df[col].isna().any():
            df[f'{col}_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna(val)
    
    return df, medians, impute_values
```

---

## Flag Columns Summary

| Category | Flag Column | Description |
|----------|-------------|-------------|
| **Age/Tenure** | `age_out_of_range_flag` | Age < 18 |
| | `tenure_negative_fix_flag` | Tenure was < 0, fixed to 0 |
| | `tenure_age_violate_flag` | Tenure > Age - 18 |
| **Balance** | `{group}_minmax_swapped_flag` | Min > Max, swapped |
| | `{group}_avg_outside_range_flag` | Avg not in [Min, Max] |
| | `{group}_imputed_from_zero_count_flag` | Missing filled with 0 (count=0) |
| | `{group}_balance_missing_flag` | Missing filled with median (count>0) |
| **Negative** | `loan_negative_flag` | Any Loan balance < 0 |
| | `td_negative_flag` | Any TermDeposit balance < 0 |

**Groups:** `CurrentAccount`, `TermDeposit`, `Loan`

---

## Experimental Options

| Option | Default | Experimental |
|--------|---------|--------------|
| Avg outside range | Keep raw | Clip to [Min, Max] |
| TermDeposit negative | Keep raw + flag | Clip to 0 |
| Tenure > Age - 18 | Keep raw + flag | Clip to Age - 18 |

```python
# Enable experimental options
EXPERIMENTAL = {
    'clip_avg_to_range': False,
    'clip_td_negative': False,
    'clip_tenure_to_age': False,
}

if EXPERIMENTAL['clip_avg_to_range']:
    for group, (min_col, avg_col, max_col) in BALANCE_GROUPS.items():
        df[avg_col] = df[avg_col].clip(lower=df[min_col], upper=df[max_col])

if EXPERIMENTAL['clip_td_negative']:
    for col in td_cols:
        df[col] = df[col].clip(lower=0)

if EXPERIMENTAL['clip_tenure_to_age']:
    df['Tenure'] = df['Tenure'].clip(upper=df['Age'] - 18)
```

---

**Document Status:** Complete  
**Version:** 1.0  
**Author:** Data Science Team
