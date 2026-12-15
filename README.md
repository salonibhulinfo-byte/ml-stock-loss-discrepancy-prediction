# ML Stock Loss and Delivery Discrepancy Prediction

**By Saloni Bhul**, Profit Protection Data Specialist, MSc Data Science
LinkedIn: https://www.linkedin.com/in/saloni-bhul-b7842b187

> Synthetic data disclaimer: all data is generated in `train_model.py` for portfolio demonstration. No employer, customer or confidential data is used. Metrics show method on synthetic data, not real world performance.

## Business problem
Profit protection and supply chain teams cannot check every delivery in depth. This project scores synthetic deliveries for high discrepancy risk before arrival, so checks, ASN follow up and audits can be prioritised where risk is highest.

## Data
3,000 synthetic delivery records generated with a fixed seed. Features include ASN error rate, supplier late days, audit exceptions in the last 90 days, damage rate, days since stocktake, staff turnover, order quantity and value, promotion and weekend flags, and category. Target is `high_risk_discrepancy` (29.8% positive).

## Method
Stratified train/test split, 2,250 train and 750 test rows. Logistic Regression with scaling and class weighting compared with Random Forest (300 trees, class weighting). No target leakage features are used for training.

## Results on held out synthetic test set
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6693 | 0.4611 | 0.6637 | 0.5441 | 0.7278 |
| Random Forest | 0.7013 | 0.4971 | 0.3901 | 0.4372 | 0.6795 |

Logistic Regression finds more high risk deliveries (higher recall), which matters when missing a discrepancy costs more than an extra check. Random Forest feature importance is in `results/feature_importance.csv` and `charts/feature_importance.png`. Top drivers are ASN error rate, days since stocktake, order quantity, damage rate and staff turnover.

## How to run
```bash
pip install -r requirements.txt
python train_model.py
```
Outputs are written to `data/`, `results/` and `charts/`.

## Skills demonstrated
Python, pandas, scikit-learn, classification, train/test validation, precision and recall trade off, ROC AUC, feature importance, profit protection and delivery discrepancy analytics.
