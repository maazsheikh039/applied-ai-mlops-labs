import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
df = pd.read_csv("data/tickets.csv")
before = len(df)
df = df.drop_duplicates("text").reset_index(drop=True)
print(f"Rows: {before} -> {len(df)} after removing exact duplicates")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["category"], test_size=0.2, stratify=df["category"], random_state=SEED
)
print(f"Train: {len(X_train)} Test: {len(X_test)}")


def make_pipe(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
candidates = {
    "MultinomialNB": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "LinearSVC": LinearSVC(),
}
print("\n5-fold CV macro-F1 on the training set:")
for name, clf in candidates.items():
    scores = cross_val_score(make_pipe(clf), X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=2)
    print(f"  {name:20s} {scores.mean():.3f} +/- {scores.std():.3f}")

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 2.0, 10.0],
    "clf__class_weight": [None, "balanced"],
}
grid = GridSearchCV(
    make_pipe(LogisticRegression(max_iter=2000)),
    param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=2,
)
grid.fit(X_train, y_train)
print("\nBest params:", grid.best_params_)
print(f"Best CV macro-F1: {grid.best_score_:.3f}")

model = grid.best_estimator_
pred = model.predict(X_test)
labels = sorted(df["category"].unique())

print("\nTest-set classification report:")
print(classification_report(y_test, pred, digits=3))
print("Confusion matrix (rows = true, columns = predicted):")
print(pd.DataFrame(confusion_matrix(y_test, pred, labels=labels), index=labels, columns=labels).to_string())

vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
names = vec.get_feature_names_out()
print("\nTop 6 features per class:")
for i, cls in enumerate(clf.classes_):
    top = np.argsort(clf.coef_[i])[-6:][::-1]
    print(f"  {cls:10s}", ", ".join(names[top]))

errors = pd.DataFrame({"text": X_test, "true": y_test, "pred": pred})
errors = errors[errors["true"] != errors["pred"]]
print(f"\nMisclassified test tickets: {len(errors)} (showing up to 5)")
for _, r in errors.head(5).iterrows():
    print(f"  [{r.true} -> {r.pred}] {r.text[:90]}")

joblib.dump(model, "models/ticket_clf.joblib")
metrics = {
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
    "best_params": {k: str(v) for k, v in grid.best_params_.items()},
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}
with open("models/metrics.json", "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2)
print("\nSaved models/ticket_clf.joblib and models/metrics.json")
