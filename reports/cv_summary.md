# Cross-Validation Summary

**Date:** 2026-01-17

**Total Combinations:** 24

## Best Configuration

| Attribute | Value |
|-----------|-------|
| Track | C_aggressive |
| Transform | none |
| Model | LGBM |
| RMSE | 1,262,604 VND |
| MAE | 993,664 VND |
| Features | 76 |

## Top 10 Results

| Rank | Track | Transform | Model | RMSE | MAE |
|------|-------|-----------|-------|------|-----|
| 1 | C_aggressive | none | LGBM | 1,262,604 | 993,664 |
| 2 | B_moderate | none | LGBM | 1,265,022 | 995,677 |
| 3 | C_aggressive | none | XGB | 1,268,046 | 998,163 |
| 4 | B_moderate | none | XGB | 1,271,485 | 1,000,595 |
| 5 | A_conservative | none | LGBM | 1,274,476 | 1,003,790 |
| 6 | C_aggressive | log1p | LGBM | 1,276,199 | 984,603 |
| 7 | C_aggressive | log1p | XGB | 1,276,982 | 986,147 |
| 8 | B_moderate | log1p | LGBM | 1,277,967 | 987,087 |
| 9 | C_aggressive | none | RF | 1,278,593 | 1,006,484 |
| 10 | A_conservative | none | XGB | 1,279,515 | 1,007,669 |

## By Track (Best per Track)

| Track | Best Model | Transform | RMSE | MAE |
|-------|------------|-----------|------|-----|
| A_conservative | LGBM | none | 1,274,476 | 1,003,790 |
| B_moderate | LGBM | none | 1,265,022 | 995,677 |
| C_aggressive | LGBM | none | 1,262,604 | 993,664 |

## By Model (Best per Model)

| Model | Best Track | Transform | RMSE | MAE |
|-------|------------|-----------|------|-----|
| Ridge | C_aggressive | none | 1,292,852 | 1,022,042 |
| RF | C_aggressive | none | 1,278,593 | 1,006,484 |
| XGB | C_aggressive | none | 1,268,046 | 998,163 |
| LGBM | C_aggressive | none | 1,262,604 | 993,664 |
