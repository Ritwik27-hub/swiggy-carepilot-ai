"""Tune refund models using stratified cross-validation on training data only."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.data import markdown_table
from src.train import make_pipeline, metrics, split_orders


def tune_models():
    x_train, x_test, y_train, y_test = split_orders()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    forest = make_pipeline(RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=2), x_train.columns)
    boosting = make_pipeline(XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=2), x_train.columns)
    searches = {
        "Random forest": GridSearchCV(forest, {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [2, 5, 10]},
                                      cv=cv, scoring="roc_auc", error_score="raise"),
        "XGBoost": RandomizedSearchCV(boosting, {"model__n_estimators": [80, 150, 250], "model__max_depth": [2, 3, 5],
                                                "model__learning_rate": [0.03, 0.05, 0.1], "model__subsample": [0.8, 1.0]},
                                       n_iter=6, random_state=42, cv=cv, scoring="roc_auc", error_score="raise"),
    }
    baseline = joblib.load("models/model_v1.pkl")
    baseline_score = cross_val_score(baseline, x_train, y_train, cv=cv, scoring="roc_auc").mean()
    candidates = {"Untuned baseline": (baseline_score, baseline)}
    rows = []
    for name, search in searches.items():
        search.fit(x_train, y_train)
        candidates[name] = (search.best_score_, search.best_estimator_)
        rows.append({"model": name, "combinations": len(search.cv_results_["params"]),
                     "best parameters": str(search.best_params_), "CV ROC AUC": search.best_score_,
                     **metrics(search.best_estimator_, x_test, y_test)})
    champion = max(candidates, key=lambda name: candidates[name][0])
    joblib.dump(candidates[champion][1], "models/model_v2.pkl")
    table = pd.DataFrame(rows)
    report = ["## Model tuning", "ROC AUC was used for five-fold training cross-validation because it measures ranking across thresholds on an imbalanced target.",
              markdown_table(table), f"The untuned baseline CV AUC is {baseline_score:.4f}. The champion is {champion}, selected by training CV AUC alone. Test metrics are for reporting."]
    path = Path("docs/modelling_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## Model tuning")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(report) + "\n", encoding="utf-8")
    return table, champion


if __name__ == "__main__":
    table, champion = tune_models()
    print(table.to_string(index=False))
    print("Champion:", champion)
