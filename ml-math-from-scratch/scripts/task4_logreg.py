"""Task 4: logistic regression from scratch vs scikit-learn."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from mlmath.gd import unscale_weights
from mlmath.linreg import train_test_split_idx
from mlmath.logreg import LogisticRegressionGD, log_loss
from mlmath.prep import Standardizer

FEATURES = ["tenure_months", "monthly_charge", "support_calls"]
df = pd.read_csv("data/churn.csv")
X = df[FEATURES].to_numpy(float)
y = df["churned"].to_numpy(float)
tr, te = train_test_split_idx(len(y), 0.2, seed=11)

sc = Standardizer().fit(X[tr])
Ztr, Zte, ytr, yte = sc.transform(X[tr]), sc.transform(X[te]), y[tr], y[te]

ours = LogisticRegressionGD(lr=1.0, epochs=20000).fit(Ztr, ytr)
sk = LogisticRegression(penalty=None, max_iter=10000, tol=1e-8).fit(Ztr, ytr)
w_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
d0 = float(np.max(np.abs(ours.w_ - w_sk)))

l2 = 0.05
C = 1.0 / (len(ytr) * l2)
ours_l2 = LogisticRegressionGD(lr=1.0, epochs=20000, l2=l2).fit(Ztr, ytr)
sk_l2 = LogisticRegression(C=C, max_iter=10000, tol=1e-8).fit(Ztr, ytr)
d1 = float(np.max(np.abs(ours_l2.w_ - np.r_[sk_l2.intercept_, sk_l2.coef_.ravel()])))

w_orig = unscale_weights(ours.w_, sc.mean_, sc.std_)
p_te = ours.predict_proba(Zte)
acc = float(np.mean((p_te >= 0.5) == yte))
ll = log_loss(yte, p_te)

pd.DataFrame({"y_true": yte.astype(int), "p_churn": p_te}).to_csv("outputs/churn_test_scores.csv", index=False)
with open("outputs/task4_logreg.json", "w") as f:
    json.dump({
        "max_diff_sklearn_noreg": d0,
        "max_diff_sklearn_l2": d1,
        "test_accuracy": acc,
        "test_log_loss": ll,
        "coef_original_units": w_orig.tolist(),
    }, f, indent=2)
print(f"Task 4 OK acc={acc:.4f} logloss={ll:.4f}")
