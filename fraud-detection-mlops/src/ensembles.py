import time
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from common import SEED, eval_metrics, init_mlflow, load_split, make_pipeline

X, y = load_split("train")
X_test, y_test = load_split("test")
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def lr():
    return make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))


def rf():
    return make_pipeline(
        RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED
        ),
        scale=False,
    )


def hgb():
    return make_pipeline(
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED),
        scale=False,
    )


def xgbm():
    return make_pipeline(
        XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
            n_jobs=2, random_state=SEED
        ),
        scale=False,
    )


candidates = {
    "logreg_balanced": lr(),
    "random_forest": rf(),
    "hist_gradient_boosting": hgb(),
    "xgboost": xgbm(),
    "stacking_lr_rf_xgb": StackingClassifier(
        estimators=[("lr", lr()), ("rf", rf()), ("xgb", xgbm())],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="predict_proba", cv=3, n_jobs=1,
    ),
}

mlflow = init_mlflow()
for name, est in candidates.items():
    t0 = time.time()
    cv = cross_val_score(est, X, y, cv=skf, scoring="average_precision", n_jobs=1)
    est.fit(X, y)
    m = eval_metrics(y_test, est.predict_proba(X_test)[:, 1])
    secs = time.time() - t0
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("task", "ensembles")
        mlflow.log_metrics({
            "cv_pr_auc_mean": float(cv.mean()),
            "cv_pr_auc_std": float(cv.std()),
            "test_pr_auc": m["pr_auc"],
            "test_roc_auc": m["roc_auc"],
            "train_seconds": secs,
        })
    print(f"{name:<24} cv_pr_auc={cv.mean():.4f} test_pr_auc={m['pr_auc']:.4f} ({secs:.0f}s)")
