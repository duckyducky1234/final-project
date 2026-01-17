# Data Validation Report

**Generated:** 2026-01-17 14:53:36

**Dataset:** train.csv

## Summary

| Metric | Value |
|--------|-------|
| Total Rows | 42,711 |
| Total Violations | 176,740 |
| Unique Bad Rows | 18,147 |
| Bad Row % | 42.49% |
| Violation Types | 20 |

## Violations by Rule

| Rule | Count | % |
|------|-------|---|
| Min_CurrentAccount_Balance_nonzero_when_count_zero | 16,256 | 38.06% |
| Avg_CurrentAccount_Balance_nonzero_when_count_zero | 16,256 | 38.06% |
| Max_CurrentAccount_Balance_nonzero_when_count_zero | 16,256 | 38.06% |
| Min_TermDeposit_Balance_nonzero_when_count_zero | 16,046 | 37.57% |
| Avg_TermDeposit_Balance_nonzero_when_count_zero | 16,046 | 37.57% |
| Max_TermDeposit_Balance_nonzero_when_count_zero | 16,046 | 37.57% |
| Min_Loan_Balance_nonzero_when_count_zero | 15,900 | 37.23% |
| Avg_Loan_Balance_nonzero_when_count_zero | 15,900 | 37.23% |
| Max_Loan_Balance_nonzero_when_count_zero | 15,900 | 37.23% |
| tenure_exceeds_adult_age | 14,493 | 33.93% |
| CurrentAccount_avg_outside_range | 3,003 | 7.03% |
| Loan_avg_outside_range | 2,116 | 4.95% |
| TermDeposit_avg_outside_range | 2,030 | 4.75% |
| Min_TermDeposit_Balance_negative | 1,923 | 4.50% |
| TermDeposit_min_gt_max | 1,801 | 4.22% |
| Max_TermDeposit_Balance_negative | 1,785 | 4.18% |
| Avg_TermDeposit_Balance_negative | 1,772 | 4.15% |
| CurrentAccount_min_gt_max | 1,680 | 3.93% |
| Loan_min_gt_max | 1,513 | 3.54% |
| schema_errors | 18 | 0.04% |

## Violation Details

### schema_errors

**Count:** 18

**Sample (first 5 rows):**

| check                          | column              | failure_case                                    | index   |
|:-------------------------------|:--------------------|:------------------------------------------------|:--------|
| greater_than(0)                | Customer_number     | KeyError("<class 'pandas.core.series.Series'>") |         |
| greater_than_or_equal_to(0)    | Age                 | KeyError("<class 'pandas.core.series.Series'>") |         |
| isin([0, 1, 2, 0.0, 1.0, 2.0]) | EB_register_channel | KeyError("<class 'pandas.core.series.Series'>") |         |
| isin([0, 1, 2, 0.0, 1.0, 2.0]) | Verify_method       | KeyError("<class 'pandas.core.series.Series'>") |         |
| greater_than_or_equal_to(0)    | No_Activity_Name    | KeyError("<class 'pandas.core.series.Series'>") |         |

### CurrentAccount_min_gt_max

**Count:** 1680

**Sample (first 5 rows):**

|   Customer_number |   Min_CurrentAccount_Balance |   Avg_CurrentAccount_Balance |   Max_CurrentAccount_Balance |
|------------------:|-----------------------------:|-----------------------------:|-----------------------------:|
|             35090 |                      76186.3 |                     -31187.8 |                      -387509 |
|             53845 |                     -23223.6 |                      69940.9 |                      -395729 |
|             60727 |                      40200.8 |                     -34708.4 |                      -299778 |
|             26912 |                      50874.3 |                      50958   |                      -896558 |
|             55652 |                     -55337.6 |                      94539.9 |                      -185524 |

### CurrentAccount_avg_outside_range

**Count:** 3003

**Sample (first 5 rows):**

|   Customer_number |   Min_CurrentAccount_Balance |   Avg_CurrentAccount_Balance |   Max_CurrentAccount_Balance |
|------------------:|-----------------------------:|-----------------------------:|-----------------------------:|
|             28835 |                    -318415   |                 -1.05189e+06 |             175255           |
|             43355 |                     -54249.3 |            -247436           |             762302           |
|              3417 |                     327156   |                  1.20241e+06 |                  1.06693e+06 |
|             42515 |                      28572.9 |              97815.8         |              89208.3         |
|             25001 |                     303022   |                  1.24674e+06 |             650450           |

### TermDeposit_min_gt_max

**Count:** 1801

**Sample (first 5 rows):**

|   Customer_number |   Min_TermDeposit_Balance |   Avg_TermDeposit_Balance |   Max_TermDeposit_Balance |
|------------------:|--------------------------:|--------------------------:|--------------------------:|
|             28835 |                 -273948   |              -1.30141e+06 |              -1.60085e+06 |
|             43355 |                  -24797.4 |         -209275           |         -339115           |
|             18378 |                 -118194   |         -342635           |         -701610           |
|             24176 |                 -140229   |         -308150           |         -552715           |
|             19559 |                  -36948.8 |         -194161           |         -246326           |

### TermDeposit_avg_outside_range

**Count:** 2030

**Sample (first 5 rows):**

|   Customer_number |   Min_TermDeposit_Balance |   Avg_TermDeposit_Balance |   Max_TermDeposit_Balance |
|------------------:|--------------------------:|--------------------------:|--------------------------:|
|             28835 |              -273948      |              -1.30141e+06 |              -1.60085e+06 |
|             62950 |                   37.8825 |          121424           |           61332.7         |
|             43355 |               -24797.4    |         -209275           |         -339115           |
|             18378 |              -118194      |         -342635           |         -701610           |
|             24176 |              -140229      |         -308150           |         -552715           |

### Loan_min_gt_max

**Count:** 1513

**Sample (first 5 rows):**

|   Customer_number |   Min_Loan_Balance |   Avg_Loan_Balance |   Max_Loan_Balance |
|------------------:|-------------------:|-------------------:|-------------------:|
|             28835 |          -285574   |       -1.58263e+06 |        -2.5949e+06 |
|             43355 |           -92270.5 |  -232139           |   -455254          |
|             61110 |            53259.8 |   228845           |     40429.6        |
|             58714 |           -11681.1 |  -184935           |   -283483          |
|             60727 |           -64236   |  -382315           |   -744936          |

### Loan_avg_outside_range

**Count:** 2116

**Sample (first 5 rows):**

|   Customer_number |   Min_Loan_Balance |   Avg_Loan_Balance |   Max_Loan_Balance |
|------------------:|-------------------:|-------------------:|-------------------:|
|             28835 |         -285574    |       -1.58263e+06 |        -2.5949e+06 |
|             43355 |          -92270.5  |  -232139           |   -455254          |
|             61110 |           53259.8  |   228845           |     40429.6        |
|             53845 |           -4099.51 |   -18455.8         |    136186          |
|             58714 |          -11681.1  |  -184935           |   -283483          |

### tenure_exceeds_adult_age

**Count:** 14493

**Sample (first 5 rows):**

|   Customer_number |     Age |   Tenure |
|------------------:|--------:|---------:|
|             14368 | 24.8921 | 10.2106  |
|             65862 | 33.5554 | 15.8336  |
|             33950 | 27.2435 | 15.2632  |
|             40108 | 35.5537 | 23.122   |
|             54028 | 25.1321 |  7.74159 |

### Min_TermDeposit_Balance_negative

**Count:** 1923

**Sample (first 5 rows):**

|   Customer_number |   Min_TermDeposit_Balance |
|------------------:|--------------------------:|
|             28835 |                 -273948   |
|             43355 |                  -24797.4 |
|             18378 |                 -118194   |
|             24176 |                 -140229   |
|             19559 |                  -36948.8 |

### Avg_TermDeposit_Balance_negative

**Count:** 1772

**Sample (first 5 rows):**

|   Customer_number |   Avg_TermDeposit_Balance |
|------------------:|--------------------------:|
|             28835 |              -1.30141e+06 |
|             43355 |         -209275           |
|             18378 |         -342635           |
|             24176 |         -308150           |
|             19559 |         -194161           |

### Max_TermDeposit_Balance_negative

**Count:** 1785

**Sample (first 5 rows):**

|   Customer_number |   Max_TermDeposit_Balance |
|------------------:|--------------------------:|
|             28835 |              -1.60085e+06 |
|             43355 |         -339115           |
|             18378 |         -701610           |
|             24176 |         -552715           |
|             19559 |         -246326           |

### Min_CurrentAccount_Balance_nonzero_when_count_zero

**Count:** 16256

**Sample (first 5 rows):**

|   Customer_number |   No_CurrentAccount |   Min_CurrentAccount_Balance |
|------------------:|--------------------:|-----------------------------:|
|             62950 |                   0 |              34288.5         |
|             65862 |                   0 |                  2.17318e+06 |
|             43355 |                   0 |             -54249.3         |
|              3417 |                   0 |             327156           |
|             12544 |                   0 |                  2.02589e+06 |

### Avg_CurrentAccount_Balance_nonzero_when_count_zero

**Count:** 16256

**Sample (first 5 rows):**

|   Customer_number |   No_CurrentAccount |   Avg_CurrentAccount_Balance |
|------------------:|--------------------:|-----------------------------:|
|             62950 |                   0 |             952541           |
|             65862 |                   0 |                  1.24734e+07 |
|             43355 |                   0 |            -247436           |
|              3417 |                   0 |                  1.20241e+06 |
|             12544 |                   0 |                  1.82497e+07 |

### Max_CurrentAccount_Balance_nonzero_when_count_zero

**Count:** 16256

**Sample (first 5 rows):**

|   Customer_number |   No_CurrentAccount |   Max_CurrentAccount_Balance |
|------------------:|--------------------:|-----------------------------:|
|             62950 |                   0 |                  1.30482e+06 |
|             65862 |                   0 |                  2.26356e+07 |
|             43355 |                   0 |             762302           |
|              3417 |                   0 |                  1.06693e+06 |
|             12544 |                   0 |                  2.25977e+07 |

### Min_TermDeposit_Balance_nonzero_when_count_zero

**Count:** 16046

**Sample (first 5 rows):**

|   Customer_number |   No_TermDeposit |   Min_TermDeposit_Balance |
|------------------:|-----------------:|--------------------------:|
|             62950 |                0 |              37.8825      |
|             65862 |                0 |               4.67874e+06 |
|             43355 |                0 |          -24797.4         |
|             40108 |                0 |               2.5504e+06  |
|              3417 |                0 |          110350           |

### Avg_TermDeposit_Balance_nonzero_when_count_zero

**Count:** 16046

**Sample (first 5 rows):**

|   Customer_number |   No_TermDeposit |   Avg_TermDeposit_Balance |
|------------------:|-----------------:|--------------------------:|
|             62950 |                0 |          121424           |
|             65862 |                0 |               1.3155e+07  |
|             43355 |                0 |         -209275           |
|             40108 |                0 |               1.00257e+07 |
|              3417 |                0 |               1.5955e+06  |

### Max_TermDeposit_Balance_nonzero_when_count_zero

**Count:** 16046

**Sample (first 5 rows):**

|   Customer_number |   No_TermDeposit |   Max_TermDeposit_Balance |
|------------------:|-----------------:|--------------------------:|
|             62950 |                0 |           61332.7         |
|             65862 |                0 |               2.29284e+07 |
|             43355 |                0 |         -339115           |
|             40108 |                0 |               1.45758e+07 |
|              3417 |                0 |               2.93007e+06 |

### Min_Loan_Balance_nonzero_when_count_zero

**Count:** 15900

**Sample (first 5 rows):**

|   Customer_number |   No_Loan |   Min_Loan_Balance |
|------------------:|----------:|-------------------:|
|             10660 |         0 |        6.9701e+06  |
|             33065 |         0 |        1.83863e+06 |
|             53833 |         0 |        1.58517e+06 |
|             47299 |         0 |        1.50731e+06 |
|             48168 |         0 |        1.45643e+07 |

### Avg_Loan_Balance_nonzero_when_count_zero

**Count:** 15900

**Sample (first 5 rows):**

|   Customer_number |   No_Loan |   Avg_Loan_Balance |
|------------------:|----------:|-------------------:|
|             10660 |         0 |        3.36833e+07 |
|             33065 |         0 |        1.35343e+07 |
|             53833 |         0 |        2.18316e+07 |
|             47299 |         0 |        6.07994e+06 |
|             48168 |         0 |        6.32849e+07 |

### Max_Loan_Balance_nonzero_when_count_zero

**Count:** 15900

**Sample (first 5 rows):**

|   Customer_number |   No_Loan |   Max_Loan_Balance |
|------------------:|----------:|-------------------:|
|             10660 |         0 |        3.70648e+07 |
|             33065 |         0 |        1.48657e+07 |
|             53833 |         0 |        3.04917e+07 |
|             47299 |         0 |        1.14319e+07 |
|             48168 |         0 |        1.17865e+08 |

## Feature Health Summary

See `feature_health.csv` for complete statistics.

### Features with Issues

| column                     |   missing_pct |   negative_pct |
|:---------------------------|--------------:|---------------:|
| Avg_CurrentAccount_Balance |             0 |        2.86343 |
| Max_CurrentAccount_Balance |             0 |        3.81635 |
| Min_CurrentAccount_Balance |             0 |        3.74377 |
| Avg_TermDeposit_Balance    |             0 |        4.14881 |
| Max_TermDeposit_Balance    |             0 |        4.17925 |
| Min_TermDeposit_Balance    |             0 |        4.50235 |
| Avg_Loan_Balance           |             0 |        3.51198 |
| Max_Loan_Balance           |             0 |        3.52837 |
| Min_Loan_Balance           |             0 |        3.63607 |