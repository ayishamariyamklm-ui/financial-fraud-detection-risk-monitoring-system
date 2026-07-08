# 🔧 Feature Engineering

## Overview

Created **35+ features** from 11 raw columns.

## Feature Categories

### Balance Features (10)

- balance_change_orig, balance_ratio_orig
- balance_drained_orig, sender_zero_after
- balance_change_dest, balance_ratio_dest
- receiver_zero_before, balance_diff_orig/dest

### Amount Features (6)

- amount_to_balance_ratio, amount_over_balance
- amount_equal_balance, log_amount
- amount_percentile, amount_category

### Time Features (8)

- hour_of_day, day_of_month, week_of_month
- hour_sin, hour_cos
- is_business_hours, is_night, is_weekend

### Encoding (5+)

- type_CASH_IN/OUT/DEBIT/PAYMENT/TRANSFER
- is_merchant

### Interactions (5)

- transfer_amount, cashout_amount
- high_amount_transfer, drained_transfer
- large_cashout

## Top Features (SHAP)

1. amount (24.5%)
2. oldbalanceOrg (18.7%)
3. newbalanceOrig (15.2%)
4. balance_drained_orig (9.8%)
5. type_TRANSFER (8.7%)
