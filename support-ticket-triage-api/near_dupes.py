import sys
sys.argv = sys.argv[:1]

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from similarity import df, X_tfidf

S = cosine_similarity(X_tfidf)
i_idx, j_idx = np.triu_indices_from(S, k=1)
mask = S[i_idx, j_idx] >= 0.9
pairs = list(zip(i_idx[mask], j_idx[mask]))

print(f"\nNear-duplicate pairs (cos >= 0.9): {len(pairs)}")
shown = 0
for i, j in pairs:
    if df.loc[i, "category"] != df.loc[j, "category"]:
        print(f"  {S[i, j]:.3f} [{df.loc[i, 'category']}] {df.loc[i, 'text'][:70]}")
        print(f"        [{df.loc[j, 'category']}] {df.loc[j, 'text'][:70]}")
        shown += 1
        if shown == 3:
            break
