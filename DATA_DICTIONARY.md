# Data Dictionary

**Dataset:** Demand Prediction (Banking Transaction Amount)  
**Competition:** Datastorm 2025  
**Version:** 1.0  
**Last Updated:** 2026-01-17

---

## Overview

| Attribute | Value |
|-----------|-------|
| **Total Columns** | 27 |
| **ID Column** | 1 (`Customer_number`) |
| **Feature Columns** | 25 |
| **Target Column** | 1 (`Avg_Trans_Amount`) |
| **Row Count (Train)** | 42,711 |

---

## Column Definitions

### 1. Customer_number

| Attribute | Value |
|-----------|-------|
| **Meaning** | Unique identifier for each customer |
| **Type** | Integer |
| **Unit** | N/A (identifier) |
| **Allowed Range** | Positive integers, unique per row |
| **Window** | Static (identifier) |
| **Sign Convention** | Always positive |
| **Related Constraints** | Must be unique; no duplicates allowed |
| **Role** | ID column — exclude from model, include in submission |

---

### 2. Client_gender

| Attribute | Value |
|-----------|-------|
| **Meaning** | Gender of the customer |
| **Type** | Binary (0/1) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1} |
| **Domain Values** | 0 = Female, 1 = Male |
| **Window** | Static (demographic) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |

---

### 3. Age

| Attribute | Value |
|-----------|-------|
| **Meaning** | Age of the customer in years |
| **Type** | Float |
| **Unit** | Years |
| **Allowed Range** | 18–120 (reasonable adult range) |
| **Observed Range** | 18–73 (from EDA) |
| **Window** | Static (snapshot at data collection) |
| **Sign Convention** | Always positive |
| **Related Constraints** | Should be ≥ 18 (banking customers); values < 18 or > 100 are anomalies |

---

### 4. Staff

| Attribute | Value |
|-----------|-------|
| **Meaning** | Whether the customer is a bank staff member |
| **Type** | Binary (0/1) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1} |
| **Domain Values** | 0 = Not staff, 1 = Bank staff |
| **Window** | Static (employment status) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |
| **⚠️ Schema Note** | Train uses `Staff`, Test uses `Staff_VIB` — rename required |

---

### 5. Tenure

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of years the customer has been with the bank |
| **Type** | Float |
| **Unit** | Years |
| **Allowed Range** | ≥ 0 |
| **Observed Range** | 0–41 (from EDA) |
| **Window** | Past (cumulative history) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | Tenure ≤ Age - 18 (logical constraint) |

---

### 6. SMS

| Attribute | Value |
|-----------|-------|
| **Meaning** | SMS banking registration status |
| **Type** | Binary (0/1) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1} |
| **Domain Values** | 0 = Not registered, 1 = Registered |
| **Window** | Static (current status) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |

---

### 7. Verify_method

| Attribute | Value |
|-----------|-------|
| **Meaning** | Verification method used by customer |
| **Type** | Categorical (Integer-encoded) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1, 2} |
| **Domain Values** | 0, 1, 2 representing different verification methods |
| **Specific Meanings** | **UNKNOWN** — not documented in dataset.md |
| **Window** | Static (current preference) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |
| **Encoding Recommendation** | One-hot for linear models; integer for tree models |

---

### 8. EB_register_channel

| Attribute | Value |
|-----------|-------|
| **Meaning** | E-banking registration channel |
| **Type** | Categorical (Integer-encoded) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1, 2} |
| **Domain Values** | 0, 1, 2 representing different registration channels |
| **Specific Meanings** | **UNKNOWN** — not documented in dataset.md |
| **Window** | Static (registration history) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |
| **Encoding Recommendation** | One-hot for linear models; integer for tree models |

---

### 9. No_Activity_Name

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of different activity types performed by the customer |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Past (historical activity) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | None |
| **Inference Method** | If UNKNOWN: `df['No_Activity_Name'].describe()` for range |

---

### 10. Type_Transactions

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of different transaction types |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Past (historical activity) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | None |

---

### 11. Avg_Trans_no_month

| Attribute | Value |
|-----------|-------|
| **Meaning** | Average number of transactions per month |
| **Type** | Float |
| **Unit** | Transactions/month |
| **Allowed Range** | ≥ 0 |
| **Observed Range** | 0–63 (from EDA) |
| **Window** | Past (historical average) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | None |
| **⚠️ Leakage Risk** | **MEDIUM** — may overlap with target period; verify temporal separation |

---

### 12. No_CurrentAccount

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of current accounts owned by the customer |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Static (current status) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | If = 0, balance columns may be 0 or NaN |

---

### 13. Avg_CurrentAccount_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Average balance in current accounts |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical average) |
| **Sign Convention** | **Negative allowed** — overdraft situations |
| **Related Constraints** | Should satisfy: `Min_CurrentAccount_Balance ≤ Avg_CurrentAccount_Balance ≤ Max_CurrentAccount_Balance` |
| **⚠️ Data Quality** | 1,223 negative values observed (2.9%); 1,523 rows violate Min/Avg/Max constraint |

---

### 14. Max_CurrentAccount_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Maximum balance in current accounts during observation period |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical maximum) |
| **Sign Convention** | **Negative allowed** — if always in overdraft |
| **Related Constraints** | Should be ≥ `Avg_CurrentAccount_Balance` ≥ `Min_CurrentAccount_Balance` |
| **⚠️ Data Quality** | 842 rows have `Min > Max` (swap error detected) |

---

### 15. Min_CurrentAccount_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Minimum balance in current accounts during observation period |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical minimum) |
| **Sign Convention** | **Negative allowed** — overdraft at some point |
| **Related Constraints** | Should be ≤ `Avg_CurrentAccount_Balance` ≤ `Max_CurrentAccount_Balance` |
| **⚠️ Data Quality** | Values may be swapped with Max; apply conditional swap fix |

---

### 16. No_TermDeposit

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of term deposit accounts |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Static (current status) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | If = 0, balance columns may be 0 or NaN |

---

### 17. Avg_TermDeposit_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Average balance in term deposit accounts |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Should be ≥ 0 (term deposits are savings) |
| **Window** | Past (historical average) |
| **Sign Convention** | **Negative is anomalous** — term deposits should not be negative |
| **Related Constraints** | Should satisfy: `Min ≤ Avg ≤ Max` |
| **⚠️ Data Quality** | 1,772 negative values observed (3.3%) — **likely data error** |
| **Hypothesis** | Negative values may indicate accounting adjustment or misclassification |

---

### 18. Max_TermDeposit_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Maximum balance in term deposit accounts |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Should be ≥ 0 |
| **Window** | Past (historical maximum) |
| **Sign Convention** | **Negative is anomalous** |
| **Related Constraints** | Should be ≥ `Avg` ≥ `Min` |
| **⚠️ Data Quality** | 913 rows have `Min > Max` (88% fixable by swap) |

---

### 19. Min_TermDeposit_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Minimum balance in term deposit accounts |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Should be ≥ 0 |
| **Window** | Past (historical minimum) |
| **Sign Convention** | **Negative is anomalous** |
| **Related Constraints** | Should be ≤ `Avg` ≤ `Max` |

---

### 20. No_Loan

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of loan accounts |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Static (current status) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | If = 0, balance columns may be 0 or NaN |

---

### 21. Avg_Loan_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Average loan balance (amount owed) |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical average) |
| **Sign Convention** | **Negative may be valid** — could indicate overpayment or credit balance |
| **Related Constraints** | Should satisfy: `Min ≤ Avg ≤ Max` |
| **⚠️ Data Quality** | 1,500 negative values observed (3.1%) |
| **Hypothesis** | Negative = overpayment, OR accounting convention (positive=debt, negative=credit) |

---

### 22. Max_Loan_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Maximum loan balance during observation period |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical maximum) |
| **Sign Convention** | Typically positive (debt); negative possible |
| **Related Constraints** | Should be ≥ `Avg` ≥ `Min` |
| **⚠️ Data Quality** | 820 rows have `Min > Max` (78% fixable by swap) |

---

### 23. Min_Loan_Balance

| Attribute | Value |
|-----------|-------|
| **Meaning** | Minimum loan balance during observation period |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | Any real number |
| **Window** | Past (historical minimum) |
| **Sign Convention** | Could be negative (if overpaid) |
| **Related Constraints** | Should be ≤ `Avg` ≤ `Max` |

---

### 24. No_CC

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of credit cards |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Static (current status) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | None |

---

### 25. No_DC

| Attribute | Value |
|-----------|-------|
| **Meaning** | Number of debit cards |
| **Type** | Integer |
| **Unit** | Count |
| **Allowed Range** | ≥ 0 |
| **Window** | Static (current status) |
| **Sign Convention** | Always non-negative |
| **Related Constraints** | None |

---

### 26. Churn

| Attribute | Value |
|-----------|-------|
| **Meaning** | Customer churn status |
| **Type** | Binary (0/1) |
| **Unit** | N/A |
| **Allowed Range** | {0, 1} |
| **Domain Values** | 0 = Active, 1 = Churned |
| **Window** | **UNKNOWN** — could be past (already churned) or future (will churn) |
| **Sign Convention** | N/A (categorical) |
| **Related Constraints** | None |
| **⚠️ Caution** | If Churn indicates future outcome, using as feature may cause leakage |

---

### 27. Avg_Trans_Amount ⭐ TARGET

| Attribute | Value |
|-----------|-------|
| **Meaning** | Average transaction amount of the customer |
| **Type** | Float |
| **Unit** | VND (Vietnamese Dong) |
| **Allowed Range** | **UNKNOWN** — logically should be ≥ 0 |
| **Observed Range** | 100,000 – 14,971,342 VND |
| **Window** | **UNKNOWN** — could be past (historical) or future (prediction target) |
| **Sign Convention** | **All positive** in train data (min = 100,000) |
| **Related Constraints** | None |
| **Role** | **TARGET VARIABLE** — predict this column |
| **Distribution** | Skewness = 0.13 (symmetric); no log transform needed |

---

## Summary Tables

### Column Types Summary

| Type | Columns | Count |
|------|---------|-------|
| **Integer** | Customer_number, No_Activity_Name, Type_Transactions, No_CurrentAccount, No_TermDeposit, No_Loan, No_CC, No_DC | 8 |
| **Float** | Age, Tenure, Avg_Trans_no_month, all Balance columns, Avg_Trans_Amount | 14 |
| **Binary (0/1)** | Client_gender, Staff, SMS, Churn | 4 |
| **Categorical** | Verify_method, EB_register_channel | 2 |

### Window Classification

| Window | Columns |
|--------|---------|
| **Static** | Customer_number, Client_gender, Age, Staff, SMS, Verify_method, EB_register_channel, No_CurrentAccount, No_TermDeposit, No_Loan, No_CC, No_DC |
| **Past (historical)** | Tenure, No_Activity_Name, Type_Transactions, Avg_Trans_no_month, all Balance columns |
| **UNKNOWN** | Churn, Avg_Trans_Amount (target) |

### Sign Convention Summary

| Convention | Columns |
|------------|---------|
| **Always positive** | Customer_number, Age, Tenure, all Count columns |
| **Negative allowed (valid)** | CurrentAccount balances (overdraft), Loan balances (overpayment) |
| **Negative anomalous** | TermDeposit balances (should be savings) |
| **N/A (categorical)** | Client_gender, Staff, SMS, Verify_method, EB_register_channel, Churn |

### Related Constraints

| Constraint | Columns | Status |
|------------|---------|--------|
| `Min ≤ Avg ≤ Max` | CurrentAccount, TermDeposit, Loan balances | ⚠️ Violated in 3-6% of rows |
| `Unique` | Customer_number | ✅ Verified |
| `Age ≥ 18` | Age | ✅ Verified |
| `Tenure ≥ 0` | Tenure | ✅ Verified |

---

## UNKNOWN Fields & Inference Methods

| Column | Unknown Attribute | Inference Method |
|--------|------------------|------------------|
| `Verify_method` | Specific meaning of 0/1/2 | Check frequency distribution; may be ordinal or nominal |
| `EB_register_channel` | Specific meaning of 0/1/2 | Check frequency distribution |
| `Churn` | Temporal window | Verify if churn is historical fact or future prediction |
| `Avg_Trans_Amount` | Temporal window | Ask organizers; assume features precede target |
| `Avg_Trans_no_month` | Temporal relationship to target | High leakage risk; verify computation period |

### Recommended Inference Queries

```python
# Check categorical value distributions
for col in ['Verify_method', 'EB_register_channel']:
    print(f"\n{col}:")
    print(train[col].value_counts(normalize=True))

# Check if Churn correlates with other features (may reveal temporal relationship)
print("\nChurn correlation with target:")
print(train.groupby('Churn')['Avg_Trans_Amount'].describe())

# Check target minimum (confirms non-negative)
print(f"\nTarget min: {train['Avg_Trans_Amount'].min()}")  # Expected: ≥ 0
```

---

## Data Quality Flags

| Issue | Affected Columns | Count | Recommended Action |
|-------|------------------|-------|-------------------|
| Min > Max | CurrentAccount, TermDeposit, Loan balances | 820–913 rows | Conditional swap |
| Negative Term Deposit | TermDeposit balances | 1,772 rows | Flag or verify with organizers |
| Column name mismatch | Staff vs Staff_VIB | All test rows | Rename `Staff_VIB` → `Staff` |

---

**Document Status:** Complete  
**Data Sources:** dataset.md, FORECAST_SPEC.md, EDA audit results  
**Author:** Data Science Team
