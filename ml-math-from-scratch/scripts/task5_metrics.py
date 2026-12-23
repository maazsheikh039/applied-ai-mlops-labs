"""Task 5: metrics, ROC/AUC, threshold selection and the accuracy paradox."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics as skm
from mlmath.metrics import (
    accuracy, auc_trapezoid, confusion_matrix, f1, precision, recall, roc_auc_rank, roc_curve
)

d = pd.read_csv("outputs/churn_test_scores.csv")
y = d["y_true"].to_numpy(int)
p = d["p_churn"].to_numpy(float)
yhat = (p >= 0.5).astype(int)

ours = {
    "accuracy": accuracy(y, yhat),
    "precision": precision(y, yhat),
    "recall": recall(y, yhat),
    "f1": f1(y, yhat),
}
sk = {
    "accuracy": skm.accuracy_score(y, yhat),
    "precision": skm.precision_score(y, yhat, zero_division=0),
    "recall": skm.recall_score(y, yhat, zero_division=0),
    "f1": skm.f1_score(y, yhat, zero_division=0),
}
cm_equal = bool(np.array_equal(confusion_matrix(y, yhat), skm.confusion_matrix(y, yhat)))
fpr, tpr, thr = roc_curve(y, p)
a_trap = auc_trapezoid(fpr, tpr)
a_rank = roc_auc_rank(y, p)
a_sk = skm.roc_auc_score(y, p)

idx = int(np.argmax(tpr >= 0.80))
t80 = float(thr[idx])
y80 = (p >= t80).astype(int)
r80, p80 = recall(y, y80), precision(y, y80)

rng = np.random.default_rng(5)
neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
keep = np.r_[neg, rng.choice(pos, size=max(1, len(neg) // 19), replace=False)]
yi, pi = y[keep], p[keep]
always0 = np.zeros_like(yi)

plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"model (AUC={a_trap:.3f})")
plt.plot([0, 1], [0, 1], "--", label="random")
plt.scatter([fpr[idx]], [tpr[idx]], color="red", zorder=3, label=f"t={t80:.2f}")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roc_churn.png", dpi=100)

with open("outputs/task5_metrics.json", "w") as f:
    json.dump({
        "ours": ours,
        "sklearn": sk,
        "cm_equal": cm_equal,
        "auc_trapezoid": a_trap,
        "auc_rank": a_rank,
        "auc_sklearn": a_sk,
        "recall80_threshold": t80,
        "recall80_recall": r80,
        "recall80_precision": p80,
        "paradox_accuracy": accuracy(yi, always0),
        "paradox_recall": recall(yi, always0),
    }, f, indent=2)
print(f"Task 5 OK AUC={a_sk:.4f} threshold={t80:.4f}")
