# Model Card: churn-predictor v1.0.0
## Intended use
Monthly ranking of active telecom customers by churn risk so the retention team can prioritize outreach.
## Model
- Algorithm: HistGradientBoostingClassifier, params {'l2_regularization': 0.40137830238462496, 'learning_rate': 0.02330103223409451, 'max_iter': 393, 'max_leaf_nodes': 9, 'min_samples_leaf': 73}
- Decision threshold: 0.10 (cost: FN=500, contact=50)
- Features: tenure_months, monthly_charges, total_charges, support_calls, senior_citizen, num_products, last_login_days, contract, internet_service, payment_method
- Excluded: retention_call_made (post-outcome leakage), customer_id
## Evaluation (hold-out test set, n=1600)
- ROC AUC 0.7919, PR AUC 0.5682
- At threshold: precision 0.3498, recall 0.9466, contact rate 0.6969
- Business cost at threshold 66750 vs 141950 at 0.5
- Top features (permutation): monthly_charges, contract, tenure_months
## Subgroup check (senior_citizen)
- senior_citizen=0: {'n': 1348, 'churn_rate': 0.254, 'recall': 0.942, 'contact_rate': 0.697}
- senior_citizen=1: {'n': 252, 'churn_rate': 0.278, 'recall': 0.971, 'contact_rate': 0.698}
## Limitations
- Trained on synthetic customer data; validate on real cohorts before production rollout.
- Assumes uniform offer cost and no negative brand impact from outreach.
- Monitor PSI monthly and trigger controlled retraining on sustained shift.
