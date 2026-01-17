# Exploratory Data Analysis (EDA) Report
**Generated:** 2026-01-17 12:51:31

## A. Dataset Overview
- **Total Rows:** 42,711
- **Total Columns:** 27
- **Dataset Size:** 9.23 MB
- **Unique Customers:** 42,711
- **Duplicate Customer IDs:** 0

### Column Type Distribution
- **Numeric Columns (23):** Customer_number, Age, Tenure, Verify_method, EB_register_channel, No_Activity_Name, Type_Transactions, Avg_Trans_no_month, Avg_Trans_Amount, No_CurrentAccount ... and 13 more
- **Categorical Columns (0):** 
- **Binary Columns (4):** Client_gender, Staff, SMS, Churn

## B. Feature-Level Profile
See attached `feature_profile.csv` for complete statistics on all columns including:
- Missing values (count & percentage)
- Cardinality (unique values & percentage)
- For **numeric features**: min, max, mean, median, std, quartiles (Q1, Q5, Q25, Q75, Q95, Q99), IQR, percentage zero/negative/positive, skewness, kurtosis, outlier counts (IQR rule 1.5x, Z-score 3σ)
- For **categorical features**: top 5 values, count of rare categories (<0.5% or <50 records)

## C. Missing Data Analysis
### Top 10 Columns with Highest Missing Rate

| Column | Missing Count | Missing % | Data Type |
|--------|---------------|-----------|----------|
| Customer_number | 0 | 0.00% | int64 |
| Client_gender | 0 | 0.00% | int64 |
| Age | 0 | 0.00% | float64 |
| Staff | 0 | 0.00% | int64 |
| Tenure | 0 | 0.00% | float64 |
| SMS | 0 | 0.00% | int64 |
| Verify_method | 0 | 0.00% | int64 |
| EB_register_channel | 0 | 0.00% | int64 |
| No_Activity_Name | 0 | 0.00% | int64 |
| Type_Transactions | 0 | 0.00% | int64 |

## D. Data Sanity Checks & Anomalies
**⚠️ 9 Potential Issues Detected:**

- **Avg_CurrentAccount_Balance**: Has 1223 negative values (may indicate overdraft/debt)
- **Avg_Loan_Balance**: Has 1500 negative values (may indicate overdraft/debt)
- **Avg_TermDeposit_Balance**: Has 1772 negative values (may indicate overdraft/debt)
- **Max_CurrentAccount_Balance**: Has 1630 negative values (may indicate overdraft/debt)
- **Max_Loan_Balance**: Has 1507 negative values (may indicate overdraft/debt)
- **Max_TermDeposit_Balance**: Has 1785 negative values (may indicate overdraft/debt)
- **Min_CurrentAccount_Balance**: Min > Max in 1680 rows
- **Min_Loan_Balance**: Min > Max in 1513 rows
- **Min_TermDeposit_Balance**: Min > Max in 1801 rows

## E. Target Variable Analysis
**Target Column:** `Avg_Trans_Amount`
- **Type:** Regression (continuous numeric)
- **Count:** 42,711 non-null values
- **Min / Max:** 100000.00 / 14971341.98
- **Mean / Median:** 5022354.47 / 5000582.70
- **Std Dev:** 2404172.21
- **Skewness:** 0.1284 (suggests log transform: NO)

### Target Correlation with Numeric Features
Top features by absolute Spearman correlation:

| Feature | Spearman Corr | P-Value |
|---------|---------------|----------|
| Avg_CurrentAccount_Balance | 0.7882 | 0.00e+00 |
| Max_CurrentAccount_Balance | 0.7798 | 0.00e+00 |
| Avg_Loan_Balance | 0.7272 | 0.00e+00 |
| Avg_TermDeposit_Balance | 0.7265 | 0.00e+00 |
| Max_Loan_Balance | 0.7199 | 0.00e+00 |
| Max_TermDeposit_Balance | 0.7152 | 0.00e+00 |
| Min_CurrentAccount_Balance | 0.6889 | 0.00e+00 |
| Min_Loan_Balance | 0.6667 | 0.00e+00 |
| Min_TermDeposit_Balance | 0.6242 | 0.00e+00 |
| Avg_Trans_no_month | 0.5874 | 0.00e+00 |
| Tenure | 0.5380 | 0.00e+00 |
| No_TermDeposit | 0.2248 | 0.00e+00 |
| No_CurrentAccount | 0.2032 | 0.00e+00 |
| No_DC | 0.0587 | 6.59e-34 |
| No_CC | 0.0531 | 5.21e-28 |

## F. Potential Data Leakage Detection
**⚠️ 1 Potential Leakage Indicators:**

- **Avg_Trans_no_month**: Name similarity with target (Avg_Trans_Amount), check for leakage

**Recommendation:** Review these features carefully. Consider removing if leakage is confirmed.

## G. Key Recommendations for Modeling

3. **Outlier Treatment:** Columns with notable outliers: Age, Tenure, Avg_Trans_no_month. Use robust scaling or outlier clipping.
5. **Negative Balances (Overdraft):** Columns ['Avg_CurrentAccount_Balance', 'Max_CurrentAccount_Balance', 'Min_CurrentAccount_Balance', 'Avg_TermDeposit_Balance', 'Max_TermDeposit_Balance', 'Min_TermDeposit_Balance', 'Avg_Loan_Balance', 'Max_Loan_Balance', 'Min_Loan_Balance'] have negative values. Confirm if valid or needs correction.
7. **Dimensionality:** Consider PCA or feature selection to reduce multicollinearity.
8. **Data Leakage:** Review F. section and verify no target information leaks into features.

## H. Output Files

- `feature_profile.csv` – Detailed statistics for all columns
- `top_outliers_by_feature.csv` – Top 20 largest/smallest values per numeric column
- `missing_by_row.csv` – Top 200 rows with most missing values
- `plots/01_target_distribution.png` – Histogram of target variable
- `plots/02_top_numeric_features.png` – Top 10 numeric features by variance
- `plots/03_top_categorical_features.png` – Top 10 categorical features
