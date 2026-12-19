"""Report regularization, feature importance and saved model metadata."""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from src.data import markdown_table
from src.predict import load_model
from src.train import make_pipeline, metrics, split_orders


def interpret_models():
    x_train, x_test, y_train, y_test = split_orders()
    regularization = []
    for penalty in ["l1", "l2"]:
        model = make_pipeline(LogisticRegression(penalty=penalty, solver="liblinear", C=1.0,
                                                max_iter=2000, random_state=42), x_train.columns).fit(x_train, y_train)
        names = model.named_steps["preprocess"].get_feature_names_out()
        coefficients = model.named_steps["model"].coef_[0]
        zeros = names[coefficients == 0].tolist()
        regularization.append({"penalty": penalty, "solver": "liblinear", "C": 1.0,
                               "zero coefficients": len(zeros), "zero features": ", ".join(zeros) or "none",
                               "test ROC AUC": metrics(model, x_test, y_test)["ROC AUC"]})
    forest = make_pipeline(RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=2,
                                                  oob_score=True, random_state=42, n_jobs=2), x_train.columns).fit(x_train, y_train)
    prep, estimator = forest.named_steps["preprocess"], forest.named_steps["model"]
    names = prep.get_feature_names_out()
    permutation = permutation_importance(estimator, prep.transform(x_test), y_test, scoring="roc_auc",
                                         n_repeats=5, random_state=42, n_jobs=1)
    importance = pd.DataFrame({"feature": names, "impurity importance": estimator.feature_importances_,
                               "permutation AUC drop": permutation.importances_mean,
                               "permutation SD": permutation.importances_std})
    top = importance.sort_values("impurity importance", ascending=False).head(10).reset_index(drop=True)
    weak = top.loc[top["permutation AUC drop"] <= 0.002, "feature"].tolist()
    report = ["## Regularization and interpretation", markdown_table(pd.DataFrame(regularization)),
              "Both logistic models use C=1 and liblinear, which supports L1. L1 can set coefficients exactly to zero, while L2 generally shrinks them.",
              f"Random forest out-of-bag accuracy is {estimator.oob_score_:.4f}.",
              "### Top ten forest features", markdown_table(top),
              "Impurity importance ranks features by reductions in tree impurity. Permutation importance measures the test ROC AUC drop after shuffling, and is reported for interpretation only.",
              "Delay and delay ratio make business sense because late arrivals can prompt refund requests. Restaurant rating can also reflect a poor food experience, although correlated features can share importance.",
              "Features with negligible or negative measured permutation drop (at most 0.002) are " + (", ".join(weak) or "none") + ". These show little independent predictive signal in this test sample."]
    path = Path("docs/modelling_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## Regularization and interpretation")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(report) + "\n", encoding="utf-8")
    registry = []
    for version in ["v1", "v2"]:
        model = load_model(version)
        estimator = model.named_steps["model"]
        params = estimator.get_params()
        keys = [k for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "C"] if k in params]
        registry.append({"version": version, "file": f"models/model_{version}.pkl", "training data": "data/processed/orders_model.csv (80% split, seed 42)",
                         "model": type(estimator).__name__, "key parameters": ", ".join(f"{k}={params[k]}" for k in keys),
                         "test ROC AUC": metrics(model, x_test, y_test)["ROC AUC"], "test F1": metrics(model, x_test, y_test)["F1"],
                         "date": date.today().isoformat()})
    Path("models/model_registry.md").write_text("# Model registry\n\n" + markdown_table(pd.DataFrame(registry)) + "\n", encoding="utf-8")
    return top


if __name__ == "__main__":
    print(interpret_models().to_string(index=False))
