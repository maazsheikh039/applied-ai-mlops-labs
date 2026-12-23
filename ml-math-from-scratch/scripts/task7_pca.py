"""Task 7: PCA on the handwritten digits dataset."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA as SKPCA
from mlmath.pca import PCA, n_components_for_variance, pca_eig

digits = load_digits()
X, labels = digits.data, digits.target
n, p = X.shape

full = PCA().fit(X)
ev_eig, _ = pca_eig(X)
eig_diff = float(np.max(np.abs(full.explained_variance_all_ - ev_eig)) / ev_eig.max())

sk = SKPCA().fit(X)
ratio_diff = float(np.max(np.abs(full.explained_variance_ratio_ - sk.explained_variance_ratio_)))
cos = np.abs(np.sum(full.components_[:10] * sk.components_[:10], axis=1))
C = full.components_
orth = float(np.max(np.abs(C @ C.T - np.eye(C.shape[0]))))

n90 = n_components_for_variance(full.explained_variance_ratio_, 0.90)
n90_sk = int(SKPCA(n_components=0.90).fit(X).n_components_)

worst = 0.0
for k in [2, 5, 10, n90, 40, 64]:
    pk = PCA(k).fit(X)
    rec = float(np.mean((X - pk.inverse_transform(pk.transform(X))) ** 2))
    pred = float((n - 1) / (n * p) * full.explained_variance_all_[k:].sum())
    if pred > 1e-9:
        worst = max(worst, abs(rec - pred) / pred)

Z = PCA(2).fit(X).transform(X)
plt.figure(figsize=(6, 5))
sc = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=6)
plt.colorbar(sc, label="digit")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig("outputs/pca_digits.png", dpi=100)

with open("outputs/task7_pca.json", "w") as f:
    json.dump({
        "eig_svd_max_diff": eig_diff,
        "max_ratio_diff": ratio_diff,
        "min_abs_cos_top10": float(cos.min()),
        "orthonormal_err": orth,
        "n90_ours": n90,
        "n90_sklearn": n90_sk,
        "recon_identity_err": worst,
    }, f, indent=2)
print(f"Task 7 OK n90={n90}")
