# Detection evaluation

Generated 2026-12-20 14:32. Alert threshold 0.55. Each split: feedback learned on the train period, metrics measured on the unseen test period.

## Average over splits

| Layer | Precision | Recall | F1 |
|---|---|---|---|
| Rules only | 0.458 | 0.818 | 0.587 |
| Isolation Forest only | 0.707 | 0.937 | 0.806 |
| Rules + ML | 0.735 | 0.874 | 0.798 |
| Rules + ML + analyst feedback | 0.986 | 0.856 | 0.915 |

Precision of the top 50 alerts: 0.867 before feedback, 0.92 after.

## Per split

### train seed 42 → test seed 7 (671 accounts, 53 abusive)

| Layer | Precision | Recall | F1 | Alerts | False pos | Missed |
|---|---|---|---|---|---|---|
| rules_only | 0.455 | 0.868 | 0.597 | 101 | 55 | 7 |
| ml_only | 0.761 | 0.962 | 0.85 | 67 | 16 | 2 |
| combined | 0.754 | 0.925 | 0.831 | 65 | 16 | 4 |
| combined_after_feedback | 1.0 | 0.906 | 0.95 | 48 | 0 | 5 |

Detected by typology (after feedback): {'account_takeover': '10/12', 'collusive_trading': '8/8', 'latency_arbitrage': '5/8', 'money_laundering': '10/10', 'multi_accounting': '15/15'}

Learned rule weights: {'R1_new_device_fast_withdrawal': 1.0, 'R2_password_change_withdrawal': 0.58, 'R3_shared_device': 0.64, 'R4_in_and_out': 0.55, 'R5_new_withdrawal_method': 1.0, 'R6_short_contract_win_rate': 0.8, 'R7_mirrored_trades': 1.0, 'R8_bonus_withdrawal': 1.0}

### train seed 7 → test seed 42 (671 accounts, 53 abusive)

| Layer | Precision | Recall | F1 | Alerts | False pos | Missed |
|---|---|---|---|---|---|---|
| rules_only | 0.484 | 0.83 | 0.611 | 91 | 47 | 9 |
| ml_only | 0.685 | 0.943 | 0.794 | 73 | 23 | 3 |
| combined | 0.746 | 0.887 | 0.81 | 63 | 16 | 6 |
| combined_after_feedback | 0.959 | 0.887 | 0.922 | 49 | 2 | 6 |

Detected by typology (after feedback): {'account_takeover': '11/12', 'collusive_trading': '7/8', 'latency_arbitrage': '6/8', 'money_laundering': '8/10', 'multi_accounting': '15/15'}

Learned rule weights: {'R1_new_device_fast_withdrawal': 1.0, 'R2_password_change_withdrawal': 0.5, 'R3_shared_device': 0.7, 'R4_in_and_out': 0.63, 'R5_new_withdrawal_method': 1.0, 'R6_short_contract_win_rate': 0.75, 'R7_mirrored_trades': 1.0, 'R8_bonus_withdrawal': 1.0}

### train seed 42 → test seed 123 (671 accounts, 53 abusive)

| Layer | Precision | Recall | F1 | Alerts | False pos | Missed |
|---|---|---|---|---|---|---|
| rules_only | 0.435 | 0.755 | 0.552 | 92 | 52 | 13 |
| ml_only | 0.676 | 0.906 | 0.774 | 71 | 23 | 5 |
| combined | 0.705 | 0.811 | 0.754 | 61 | 18 | 10 |
| combined_after_feedback | 1.0 | 0.774 | 0.872 | 41 | 0 | 12 |

Detected by typology (after feedback): {'account_takeover': '11/12', 'collusive_trading': '5/8', 'latency_arbitrage': '3/8', 'money_laundering': '7/10', 'multi_accounting': '15/15'}

Learned rule weights: {'R1_new_device_fast_withdrawal': 1.0, 'R2_password_change_withdrawal': 0.58, 'R3_shared_device': 0.64, 'R4_in_and_out': 0.55, 'R5_new_withdrawal_method': 1.0, 'R6_short_contract_win_rate': 0.8, 'R7_mirrored_trades': 1.0, 'R8_bonus_withdrawal': 1.0}

