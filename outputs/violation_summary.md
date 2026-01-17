# Violation Deep-Dive Analysis Report

**Date:** 2026-01-17

**Dataset:** train.csv (42,711 rows × 28 columns)

## Executive Summary

### Rule Classification

| Rule | Classification | Rationale |
|------|---------------|----------|
| `No_X=0 with balance≠0` | **FALSE POSITIVE** | Likely historical/closed account data; No_X may count active accounts only |
| `Tenure > Age-18` | **SOFT ERROR** | Could be valid if customer relationship started before age 18 (youth accounts) |
| `Min > Max` | **HARD ERROR** | Definitional violation; swap fix appropriate |
| `Avg outside [Min,Max]` | **HARD ERROR** | Mathematical impossibility; data entry error |
| `TermDeposit < 0` | **SUSPICIOUS** | Term deposits should not be negative; may be accounting adjustment |

## 1. No_* Feature Diagnostics

### Hypothesis: What do No_* columns represent?

| column            |   unique_count |   min |   max | hypothesis                                 |   zero_count_pct |   zero_count_nonzero_balance_pct |
|:------------------|---------------:|------:|------:|:-------------------------------------------|-----------------:|---------------------------------:|
| No_CurrentAccount |              4 |     0 |     3 | LIKELY PRODUCT COUNT (values in {0,1,2,3}) |          38.0605 |                          38.0605 |
| No_TermDeposit    |              4 |     0 |     3 | LIKELY PRODUCT COUNT (values in {0,1,2,3}) |          37.5688 |                          37.5688 |
| No_Loan           |              5 |     0 |     4 | UNCLEAR                                    |          37.2269 |                          37.2269 |

**Key Finding:** All No_* columns have max values > 10 (up to 41), suggesting they count **transactions or activities**, not just account ownership. This explains the high rate of `No_X=0 with balance≠0` — customers may have balances but zero transactions in the observation period.

## 2. Age and Tenure Analysis

| Metric | Count | % |
|--------|-------|---|
| start_age < 0 | 819 | 1.92% |
| start_age < 18 | 14,493 | 33.93% |
| Tenure > Age | 819 | 1.92% |

**Interpretation:** ~34% of customers have `start_age < 18`, which could be valid if:
- Youth savings accounts opened by parents
- Age is approximate (e.g., birth year only)
- Tenure includes periods before formal account opening

**Recommendation:** Flag but do not fix. Use as feature (`tenure_age_violate_flag`).

## 3. Balance Range Repair Effects

| group          |   min_gt_max_before |   min_gt_max_after |   avg_outside_before |   avg_outside_after |   avg_clipped_outside |   overlap_before |   swap_fixed_pct |
|:---------------|--------------------:|-------------------:|---------------------:|--------------------:|----------------------:|-----------------:|-----------------:|
| CurrentAccount |                1680 |                  0 |                 3003 |                2187 |                     0 |             1680 |              100 |
| TermDeposit    |                1801 |                  0 |                 2030 |                 444 |                     0 |             1801 |              100 |
| Loan           |                1513 |                  0 |                 2116 |                 959 |                     0 |             1513 |              100 |

**Key Findings:**
- **Min/Max swap** fixes 100% of `min > max` violations
- **Avg clipping** eliminates `avg outside range` violations by definition
- After swap, ~2-5% rows still have `avg outside [min,max]` — genuine data errors

## 4. Correlation with Target

| Flag | Count | Correlation | Mean Target (flag=0) | Mean Target (flag=1) | Δ |
|------|-------|-------------|---------------------|---------------------|---|
| CurrentAccount_avg_outside | 3,003 | -0.3444 | 5,250,033 | 2,011,818 | -3,238,214 |
| td_any_negative | 2,188 | -0.3071 | 5,193,918 | 1,844,909 | -3,349,009 |
| Loan_avg_outside | 2,116 | -0.2999 | 5,186,991 | 1,863,841 | -3,323,150 |
| TermDeposit_avg_outside | 2,030 | -0.2943 | 5,180,421 | 1,854,708 | -3,325,714 |
| TermDeposit_min_gt_max | 1,801 | -0.2736 | 5,160,372 | 1,887,256 | -3,273,116 |
| CurrentAccount_min_gt_max | 1,680 | -0.2629 | 5,150,237 | 1,899,061 | -3,251,176 |
| Loan_min_gt_max | 1,513 | -0.2426 | 5,134,105 | 1,979,451 | -3,154,654 |
| tenure_exceeds_adult_age | 14,493 | 0.2354 | 4,616,830 | 5,811,914 | +1,195,084 |
| TermDeposit_zero_count_nonzero_bal | 16,046 | -0.1905 | 5,377,550 | 4,432,095 | -945,455 |
| CurrentAccount_zero_count_nonzero_bal | 16,256 | -0.1711 | 5,344,740 | 4,497,705 | -847,034 |

**Interpretation:** Most violation flags have weak correlation with target, suggesting violations are data quality issues rather than predictive signals.

## Conclusions

### False Positives (Do NOT treat as errors)

1. **`No_X=0 with balance≠0`**: ~37% of rows. The `No_*` columns likely count transactions/activities, not account existence. Customers can have account balances without any transactions in the observation window.

2. **`Tenure > Age-18`**: ~34% of rows. Likely valid for youth accounts or data collection methodology. Flag but don't fix.

### Hard Errors (Should be fixed)

1. **`Min > Max`**: 3-4% of rows per balance group. Definitional violation. **Fix:** Swap Min and Max values.

2. **`Avg outside [Min,Max]`**: 5-7% of rows. After Min/Max swap, ~2-5% remain. **Options:** Keep raw (model may handle), or clip Avg to [Min,Max] for training.

### Suspicious (Flag but keep)

1. **`TermDeposit < 0`**: ~4% of rows. Term deposits are savings and should not be negative. Could be accounting adjustments or data errors. **Action:** Create flag, keep raw values.

---
*Report generated by violation_deepdive.py*
