# Model Card: loan-default-risk v1.0.0

## Intended use
Rank consumer-loan applications by probability of default. Applications with probability >= 0.16 are REFERRED to a human underwriter; others are approved. Not for automated rejection without human review.

## Model
- Estimator: LogisticRegression in a scikit-learn Pipeline (median imputation, scaling, one-hot encoding, debt/loan-to-income ratios)
- Features: age, income, loan_amount, credit_score, years_employed, existing_debt, region
- Excluded on purpose: gender (sensitive attribute)
- Threshold chosen on out-of-fold training predictions with cost FN=5.0, FP=1.0

## Evaluation (held-out test set, n=1000)
| Metric | Original (with gender) | Candidate (no gender) |
|---|---:|---:|
| ROC AUC | 0.7614 | 0.7597 |
| Business cost | 557.0 | 552.0 |
| Disparate impact (approval) | 0.5961 | 0.9176 |
| TPR gap | 0.0188 | 0.0539 |

## Most influential features (permutation importance)
- age: 0.0023
- region: 0.0031
- years_employed: 0.0116
- existing_debt: 0.0782

## Known limitations and risks
- Training labels contain historical bias against female applicants; removing the gender column does not correct biased labels, and proxies may exist in real data.
- Trained on synthetic data; must be re-validated on production data before use.
- Monitor input drift and per-group approval rates after deployment.
