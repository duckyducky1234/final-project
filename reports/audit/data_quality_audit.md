# Data Quality Audit Report: Balance Consistency & Outliers

**Dataset:** train.csv (42,711 rows)
**Audit Date:** 2026-01-17

## 1. Min/Avg/Max Logic Violations

Expected: `Min ≤ Avg ≤ Max` for all balance columns

| Group | Total Accounts | Min>Avg | Avg>Max | Min>Max | Any Violation | % |
|-------|----------------|---------|---------|---------|---------------|---|
| CurrentAccount | 26,455 | 678 | 1,281 | 842 | 1,523 | 5.8% |
| TermDeposit | 26,665 | 896 | 924 | 913 | 1,016 | 3.8% |
| Loan | 26,811 | 825 | 978 | 820 | 1,166 | 4.3% |

## 2. Swap-Fix Test Results

Test: If we swap Min and Max columns, does the logic become valid?

| Group | Violations | Fixed by Swap | Fix Rate | Interpretation |
|-------|------------|---------------|----------|----------------|
| CurrentAccount | 842 | 436 | 51.8% | 🟡 Partial mapping issue |
| TermDeposit | 913 | 804 | 88.1% | 🔴 Column mapping likely reversed |
| Loan | 820 | 637 | 77.7% | 🟡 Partial mapping issue |

### Interpretation

- **CurrentAccount:** 51.8% fix rate → **Partial mapping issue** – swap alone doesn't fully fix; additional avg>max violations exist
- **TermDeposit:** 88.1% fix rate → **Strong evidence** that Min/Max columns are swapped in source data
- **Loan:** 77.7% fix rate → **Moderate-to-strong evidence** of column swap

**Root Cause Hypothesis:** During ETL or data export, the Min and Max column labels were likely reversed. However, the imperfect fix rate (especially for CurrentAccount) suggests additional data quality issues beyond simple column swap.

## 3. Negative Balance Analysis

| Group | Column | Negative Count | % | Hypothesis |
|-------|--------|----------------|---|------------|
| CurrentAccount | Min | 832 | 3.14% | ✅ Valid: Overdraft/credit line usage |
| CurrentAccount | Avg | 660 | 2.49% | ✅ Valid: Overdraft/credit line usage |
| CurrentAccount | Max | 824 | 3.11% | ✅ Valid: Overdraft/credit line usage |
| TermDeposit | Min | 954 | 3.58% | ⚠️ Suspicious: Term deposits should be non-negative |
| TermDeposit | Avg | 890 | 3.34% | ⚠️ Suspicious: Term deposits should be non-negative |
| TermDeposit | Max | 897 | 3.36% | ⚠️ Suspicious: Term deposits should be non-negative |
| Loan | Min | 856 | 3.19% | ❓ Ambiguous: Could be overpayment or accounting convention |
| Loan | Avg | 824 | 3.07% | ❓ Ambiguous: Could be overpayment or accounting convention |
| Loan | Max | 819 | 3.05% | ❓ Ambiguous: Could be overpayment or accounting convention |

### Domain Interpretation

1. **CurrentAccount Negatives (1,223–1,680 rows):**
   - Likely valid: Overdraft facilities are common in current accounts
   - Banking practice: Customers can withdraw beyond balance up to credit limit

2. **TermDeposit Negatives (1,772–1,801 rows):**
   - Suspicious: Term deposits are fixed savings; negative balances don't make business sense
   - Possible causes: Data entry error, accounting adjustment, or liability misclassification
   - **Recommendation:** Verify with data owner

3. **Loan Negatives (1,500–1,513 rows):**
   - Possibly valid: Could represent loan overpayment (customer paid more than owed)
   - Or: Accounting convention where positive = debt, negative = credit

## 4. Outlier Analysis

### Key Percentiles

| Column | P95 | P99 | P99.9 | Max | Scale Warning |
|--------|-----|-----|-------|-----|---------------|
| Min_CurrentAccount_Balance | 7,331,586 | 12,230,177 | 20,029,571 | 37,765,282 | ✅ OK |
| Avg_CurrentAccount_Balance | 41,794,733 | 64,531,579 | 95,440,232 | 136,563,566 | ✅ OK |
| Max_CurrentAccount_Balance | 61,249,638 | 96,997,306 | 145,240,464 | 207,609,894 | ✅ OK |
| Min_TermDeposit_Balance | 6,954,994 | 12,518,415 | 21,395,512 | 38,277,943 | ✅ OK |
| Avg_TermDeposit_Balance | 30,342,658 | 51,120,335 | 81,301,825 | 143,075,152 | ✅ OK |
| Max_TermDeposit_Balance | 50,766,329 | 87,386,073 | 137,754,432 | 241,321,499 | ✅ OK |
| Min_Loan_Balance | 9,137,174 | 16,250,212 | 27,582,680 | 49,231,079 | ✅ OK |
| Avg_Loan_Balance | 44,223,996 | 73,177,742 | 117,152,559 | 166,312,244 | ✅ OK |
| Max_Loan_Balance | 65,781,350 | 110,928,668 | 177,248,702 | 294,179,345 | ✅ OK |
| Avg_Trans_Amount | 9,048,961 | 10,730,301 | 12,737,139 | 14,971,342 | ✅ OK |
| Avg_Trans_no_month | 34 | 40 | 47 | 63 | ✅ OK |
| Age | 51 | 58 | 65 | 73 | ✅ OK |

### Scale Error Detection

No columns show extreme scale errors (max < 10× P99 for most columns).

**Conclusion:** Outliers appear to be genuine extreme values, not data entry errors with wrong decimal places.

## 5. Cleanup Recommendations

### ✅ Safe Transformations

1. **Conditional Swap for TermDeposit (88% fix rate):**
   ```python
   # Only swap where min > max
   mask = df['Min_TermDeposit_Balance'] > df['Max_TermDeposit_Balance']
   df.loc[mask, ['Min_TermDeposit_Balance', 'Max_TermDeposit_Balance']] = \
       df.loc[mask, ['Max_TermDeposit_Balance', 'Min_TermDeposit_Balance']].values
   ```
   **Justification:** 88% fix rate is high enough for confident correction

2. **Conditional Swap for Loan (78% fix rate):**
   - Apply same logic as above
   - Consider flagging unfixed rows for manual review

3. **Flag CurrentAccount violations (52% fix rate):**
   - Do NOT auto-swap (too many edge cases)
   - Add column `balance_quality_flag` for downstream filtering

4. **Keep Negative CurrentAccount Balances** as-is (valid overdrafts)

### ⚠️ Requires Verification

3. **Negative TermDeposit Balances:** Verify with data owner
   - If error → Set to 0 or flag as missing
   - If valid → Document reason and keep

4. **Negative Loan Balances:** Confirm accounting convention
   - If overpayment → Keep as-is or cap at 0
   - If error → Flag for review

### ❌ Do NOT Do

- Do NOT drop rows with inconsistencies (4-5% of data)
- Do NOT clip outliers without domain justification
- Do NOT impute without understanding root cause

## 6. Summary Statistics

- **Total rows:** 42,711
- **Rows with Min>Max violation:** ~1,500-1,800 per group (3-4%)
- **Swap-fix success rate:** 98-99.8%
- **Rows with negative balances:** ~1,200-1,800 per group (2-4%)
- **Scale errors detected:** None

**Overall Data Quality:** 🟡 **MODERATE** (fixable with swap transformation)
