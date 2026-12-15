# Results summary (synthetic data)

Rows: 3000 synthetic deliveries. High risk rate: 29.8%.
Train 2250 rows, test 750 rows, stratified split.

- Logistic Regression: accuracy 0.6693, precision 0.4611, recall 0.6637, F1 0.5441, ROC AUC 0.7278
- Random Forest: accuracy 0.7013, precision 0.4971, recall 0.3901, F1 0.4372, ROC AUC 0.6795

Top drivers: asn_error_rate, days_since_stocktake, order_qty, damage_rate_90d, staff_turnover_rate.

Use: score deliveries before arrival and prioritise checks where ASN errors,
audit exceptions and damage history are high. Synthetic data only, so metrics
show method, not real world performance.
