# Prediction Specification Document

**Dataset:** Demand Prediction (Banking Transaction Amount)  
**Competition:** Datastorm 2025  
**Created:** 2026-01-17  
**Revision:** v2.0 (Competition-Ready)

---

## 1. Target Variable Definition

### Target Column
- **Name:** `Avg_Trans_Amount`
- **Description:** Average transaction amount of the customer (in VND)
- **Type:** Continuous numeric (tabular regression task)
- **Unit:** Vietnamese Dong (VND)

### Prediction Task Type

| Attribute | Value | Evidence |
|-----------|-------|----------|
| **Task Type** | **Tabular Regression** | Cross-sectional customer data |
| **Temporal Columns** | None found | Dataset has no `date`, `month`, `period`, `snapshot` columns |
| **Data Structure** | **Cross-sectional snapshot** | Features represent aggregated customer profile at fixed point |

**Interpretation:**  
This is a **tabular regression** problem on cross-sectional data, NOT a time-series forecasting task. The target `Avg_Trans_Amount` represents:
- Customer's average transaction amount over a **fixed historical period** (e.g., past 3-6 months)
- OR a **future period** to be predicted from current state features

⚠️ **CRITICAL AMBIGUITY:** Without explicit documentation, we cannot definitively determine if:
1. Features are from Period T and target is from Period T (contemporaneous → leakage risk)
2. Features are from Period T-1 and target is from Period T (proper prediction setup)

---

## 2. Feature Window Analysis

### Available Temporal-Related Features

| Feature | Description | Temporal Interpretation |
|---------|-------------|------------------------|
| `Tenure` | Years with bank | Cumulative (historical) |
| `Age` | Customer age | Point-in-time snapshot |
| `Avg_Trans_no_month` | Average transactions per month | Historical average |
| `Avg_*_Balance` | Average balance metrics | Historical average |
| `Min_*_Balance` | Minimum balance metrics | Historical minimum |
| `Max_*_Balance` | Maximum balance metrics | Historical maximum |

### Categorical Features (Require Encoding)

| Feature | Cardinality | Recommended Encoding |
|---------|-------------|---------------------|
| `Verify_method` | 3 (0, 1, 2) | One-hot or leave as ordinal (low cardinality) |
| `EB_register_channel` | 3 (0, 1, 2) | One-hot or leave as ordinal (low cardinality) |

**Note:** These are **nominal categorical** features, not ordinal. Tree-based models (XGBoost, LightGBM) can handle integer encoding directly; linear models require one-hot encoding.

### Feature Window Hypothesis

Based on naming conventions and banking domain knowledge:

```
┌─────────────────────────────────────────────────────────────────┐
│                  HYPOTHESIZED DATA STRUCTURE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Feature Window (e.g., Past 6 months)    Target Period          │
│  ────────────────────────────────────    ─────────────          │
│                                                                 │
│  [Avg/Min/Max Balances]                  [Avg_Trans_Amount]     │
│  [Transaction counts]                    (Prediction target)    │
│  [Demographics snapshot]                                        │
│                                                                 │
│  ◀──────────── T-6m ──────────▶ T       ◀───── T+? ─────▶       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Best Assumption:** Features represent a customer's **historical profile** used to predict **transaction behavior**.

---

## 3. Leakage & Correlation Risk Assessment

### Risk Classification

| Feature | Risk Type | Level | Reason |
|---------|-----------|-------|--------|
| `Avg_Trans_no_month` | **Leakage Risk** | 🟡 MEDIUM | Could be computed from same period as target |
| `Avg_Trans_no_month` | **Proxy/High Correlation** | 🟠 HIGH | Transaction frequency strongly correlates with transaction amount |
| `Type_Transactions` | Proxy/Correlation | 🟡 MEDIUM | Transaction diversity may correlate with amounts |
| `No_Activity_Name` | Low | 🟢 LOW | Activity types less directly related |
| Balance features | Low | 🟢 LOW | Account balances separate from transaction amounts |

### Leakage vs Proxy Risk Distinction

- **Leakage Risk:** Feature contains information from the target period (causes overfitting, poor generalization)
- **Proxy/High Correlation Risk:** Feature is legitimate but highly correlated (may dominate model, reduce interpretability)

### Leakage Verification Needed

**Question to Organizers:**
> "Is `Avg_Trans_no_month` computed from a period **prior to** the target period, or from the **same period** as `Avg_Trans_Amount`?"

| Scenario | Action |
|----------|--------|
| Same period | ❌ Remove from features (leakage) |
| Prior period | ✅ Safe to use, but monitor correlation dominance |

---

## 4. Input Schema

### Train Data (`data/train.csv`)

| Column | Type | Description | Use |
|--------|------|-------------|-----|
| `Customer_number` | Integer | Unique customer ID | ID (exclude from model) |
| `Client_gender` | Binary (0/1) | Gender | Feature |
| `Age` | Float | Age in years | Feature |
| `Staff` | Binary (0/1) | Bank staff indicator | Feature |
| `Tenure` | Float | Years with bank | Feature |
| `SMS` | Binary (0/1) | SMS banking registered | Feature |
| `Verify_method` | Categorical (0/1/2) | Verification method | Feature |
| `EB_register_channel` | Categorical (0/1/2) | E-banking channel | Feature |
| `No_Activity_Name` | Integer | Activity types count | Feature |
| `Type_Transactions` | Integer | Transaction types count | Feature |
| `Avg_Trans_no_month` | Float | Avg transactions/month | Feature (⚠️ check leakage) |
| `No_CurrentAccount` | Integer | Current account count | Feature |
| `Avg_CurrentAccount_Balance` | Float | Avg current account balance | Feature |
| `Max_CurrentAccount_Balance` | Float | Max current account balance | Feature |
| `Min_CurrentAccount_Balance` | Float | Min current account balance | Feature |
| `No_TermDeposit` | Integer | Term deposit count | Feature |
| `Avg_TermDeposit_Balance` | Float | Avg term deposit balance | Feature |
| `Max_TermDeposit_Balance` | Float | Max term deposit balance | Feature |
| `Min_TermDeposit_Balance` | Float | Min term deposit balance | Feature |
| `No_Loan` | Integer | Loan count | Feature |
| `Avg_Loan_Balance` | Float | Avg loan balance | Feature |
| `Max_Loan_Balance` | Float | Max loan balance | Feature |
| `Min_Loan_Balance` | Float | Min loan balance | Feature |
| `No_CC` | Integer | Credit card count | Feature |
| `No_DC` | Integer | Debit card count | Feature |
| `Churn` | Binary (0/1) | Churn status | Feature (use cautiously) |
| **`Avg_Trans_Amount`** | Float | **TARGET** | Target variable |

**Total:** 27 columns (1 ID + 25 features + 1 target)

### Test Data (`example/input/test.csv`)

Same schema as train, **EXCEPT:**
- ❌ `Avg_Trans_Amount` column is **NOT present** (to be predicted)
- ⚠️ **Column name mismatch detected:** `Staff_VIB` in test vs `Staff` in train

### Schema Discrepancy & Mapping

| Train Column | Test Column | Action |
|--------------|-------------|--------|
| `Staff` | `Staff_VIB` | **Rename required** in preprocessing |

**Preprocessing code:**
```python
# Apply to both train and test for consistency
if 'Staff_VIB' in df.columns:
    df = df.rename(columns={'Staff_VIB': 'Staff'})
```

### Schema Validation Checklist

Run these checks automatically before train/predict:

- [ ] **Column count match:** `len(train.columns) == len(test.columns) + 1` (target excluded)
- [ ] **Column name alignment:** After renaming, `set(train.drop('Avg_Trans_Amount', axis=1).columns) == set(test.columns)`
- [ ] **Data type consistency:** `train[col].dtype == test[col].dtype` for all shared columns
- [ ] **No unexpected nulls in ID:** `test['Customer_number'].isna().sum() == 0`
- [ ] **Unique IDs in test:** `test['Customer_number'].nunique() == len(test)`
- [ ] **Balance swap applied consistently:** If Min/Max swap applied to train, must apply to test

---

## 5. Output Schema (Submission Format)

### Required Format

| Column | Type | Description |
|--------|------|-------------|
| `Customer_number` | Integer | Customer ID from test data |
| `Avg_Trans_Amount` | Float | Predicted average transaction amount |

### File Specification

| Attribute | Requirement | Source |
|-----------|-------------|--------|
| **Filename** | `submission.csv` | Fixed in `predict.py` |
| **Header** | `Customer_number,Avg_Trans_Amount` | Validated in `validate_submission.sh` |
| **Delimiter** | Comma (`,`) | CSV format |
| **Row Count** | Must match test data rows | 1 prediction per customer |
| **Decimal Precision** | ❌ **NOT SPECIFIED** | Default pandas float output |
| **Sorting** | ❌ **NOT SPECIFIED** | Preserve test data order |
| **Rounding** | ❌ **NOT SPECIFIED** | Full precision acceptable |

### Validation Rules (from `validate_submission.sh`)

```bash
# Header must be exactly:
Customer_number,Avg_Trans_Amount

# Customer_number: Integers only
$1 !~ /^[0-9]+$/  → ERROR

# Avg_Trans_Amount: Numeric (int or float, can be negative)
# ⚠️ CRITICAL: Regex does NOT accept scientific notation (e.g., 1.2e+06)
$2 !~ /^-?[0-9]+\.?[0-9]*$/  → ERROR

# Exactly 2 columns per row
NF != 2  → ERROR
```

### ⚠️ CRITICAL: Float Format Requirement

**The validator regex rejects scientific notation.** Large predictions may default to scientific notation (e.g., `1.234567e+06`), causing submission failure.

**Required:** Always export with explicit float format:

```python
# CORRECT - explicit decimal format
result_df.to_csv(output_file, index=False, float_format='%.6f')

# WRONG - may produce scientific notation for large values
result_df.to_csv(output_file, index=False)  # ❌ RISKY
```

| float_format | Example Output | Validator |
|--------------|----------------|-----------|
| `%.6f` | `5420913.316964` | ✅ PASS |
| `%.10f` | `5420913.3169638720` | ✅ PASS |
| Default | `1.234567e+06` | ❌ FAIL |

### Example Output

```csv
Customer_number,Avg_Trans_Amount
1,5420913.316964
2,4850221.123457
3,6123456.789012
```

---

## 6. Key Uncertainties & Assumptions

### ❓ Unresolved Questions

| Question | Impact | Assumption Used |
|----------|--------|-----------------|
| What is the prediction horizon? | Model interpretation | Cross-sectional snapshot, no explicit horizon |
| Are features from prior period? | Leakage risk | Assume yes (features precede target) |
| Is `Avg_Trans_no_month` safe? | Feature selection | Include with caution, monitor correlation |
| Should predictions be non-negative? | Post-processing | See Section 7 for conditional approach |
| Is output sorted? | Submission format | No sorting required, but preserve test order |

### ✅ Confirmed Facts

- Target: `Avg_Trans_Amount` (VND, continuous)
- Task: **Tabular Regression** (cross-sectional, not time-series)
- Evaluation: Likely RMSE or MAE (not explicitly stated)
- Format: 2-column CSV (Customer_number, Avg_Trans_Amount)
- No time column in dataset (cross-sectional snapshot)
- **Float format required:** Must use `float_format='%.6f'` to avoid scientific notation

---

## 7. Recommended Preprocessing

### Based on Analysis

1. **Drop ID column:** `Customer_number` (use only for output)
2. **Drop target from features:** `Avg_Trans_Amount` (obviously)
3. **Column renaming:** Map `Staff_VIB` → `Staff` for consistency
4. **Consider dropping:** `Avg_Trans_no_month` if leakage confirmed
5. **Categorical encoding:** `Verify_method`, `EB_register_channel` — use integer encoding for tree models, one-hot for linear models

### Min/Max Balance Swap Rule

**Problem:** Some rows have `Min_*_Balance > Max_*_Balance` (data entry error)

**Rule:** Apply conditional swap where violated:

```python
for group in ['CurrentAccount', 'TermDeposit', 'Loan']:
    min_col = f'Min_{group}_Balance'
    max_col = f'Max_{group}_Balance'
    
    # Identify rows where min > max
    mask = df[min_col] > df[max_col]
    
    # Swap only those rows
    df.loc[mask, [min_col, max_col]] = df.loc[mask, [max_col, min_col]].values
```

⚠️ **CRITICAL:** Apply this transformation **identically** to both train and test sets.

### Post-Processing: Ensuring Non-Negative Predictions

**Step 1:** Verify target distribution in train:
```python
target_min = train['Avg_Trans_Amount'].min()
has_negative_target = target_min < 0
```

**Step 2:** Choose approach based on target:

| Target Distribution | Recommended Approach |
|---------------------|---------------------|
| **Always ≥ 0** (verified) | Use `log1p(y)` transform during training, `expm1(pred)` at inference |
| **Has negatives** | Train on raw target, apply `np.clip(pred, 0, None)` only if business logic requires |

**Preferred approach (if target ≥ 0):**
```python
# Training
y_train_log = np.log1p(y_train)
model.fit(X_train, y_train_log)

# Inference (guarantees positive output)
pred_log = model.predict(X_test)
pred = np.expm1(pred_log)  # Always > -1, practically ≥ 0
```

**Why log1p/expm1 is better than clip:**
- Clip distorts metric (RMSE penalizes large errors)
- log1p/expm1 naturally constrains output to positive domain
- Better gradient behavior during training

### Order Preservation for Submission

⚠️ If pipeline includes merge/join operations:

```python
# BEFORE any join, save original order
test_order = test['Customer_number'].copy()

# ... preprocessing, prediction ...

# AFTER prediction, restore original order
result = result.set_index('Customer_number').loc[test_order].reset_index()
result.to_csv('submission.csv', index=False, float_format='%.6f')
```

### Column Name Mapping

| Train Column | Test Column | Action |
|--------------|-------------|--------|
| `Staff` | `Staff_VIB` | Rename in preprocessing |

---

## 8. Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                   PREDICTION SPECIFICATION                      │
├─────────────────────────────────────────────────────────────────┤
│  Target:           Avg_Trans_Amount (VND, continuous)           │
│  Task:             Tabular Regression (cross-sectional)         │
│  Horizon:          Not applicable (snapshot data)               │
│  Leakage Risk:     Medium (Avg_Trans_no_month needs review)     │
│                                                                 │
│  Input:            26 features + 1 ID                           │
│  Output:           Customer_number, Avg_Trans_Amount            │
│  Format:           CSV, float_format='%.6f' REQUIRED            │
│  Constraints:      Predictions should be ≥ 0 (use log1p/expm1)  │
│  Schema Fix:       Rename Staff_VIB → Staff in test             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 9. Changelog

| Version | Date | Changes |
|---------|------|---------|
| v2.0 | 2026-01-17 | Competition-ready revision |

### v2.0 Changes (2026-01-17)

- **[SUBMISSION]** Added explicit `float_format='%.6f'` requirement — validator regex rejects scientific notation
- **[POST-PROCESS]** Replaced unconditional clip with conditional approach: prefer `log1p/expm1` if target always ≥ 0
- **[TASK WORDING]** Changed "forecast" terminology to "tabular regression / cross-sectional snapshot" throughout
- **[LEAKAGE]** Distinguished "leakage risk" vs "proxy/high correlation risk" for `Avg_Trans_no_month`
- **[CATEGORICAL]** Added section on `Verify_method` & `EB_register_channel` encoding recommendations
- **[MIN/MAX SWAP]** Documented conditional swap rule with code snippet; emphasized apply to both train & test
- **[ORDER]** Added note on preserving test order if pipeline uses merge/join operations
- **[SCHEMA]** Added "Schema Validation Checklist" (6 automated checks before train/predict)
- **[SCHEMA]** Documented `Staff` vs `Staff_VIB` column name mismatch with rename code

---

**Document Status:** Competition-Ready (v2.0)  
**Last Updated:** 2026-01-17  
**Author:** Data Science Team
