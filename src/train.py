"""Train and evaluate untuned refund-risk models with a held-out test set."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import markdown_table

NUMERIC = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
           "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days", "orders_last_90d",
           "avg_order_value_inr", "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
           "value_per_item", "membership_level_code", "is_high_value"]
PREFIXES = ("city_tier_", "cuisine_category_", "payment_mode_", "weather_")


def split_orders():
    """Return a reproducible stratified 80/20 split."""
    df = pd.read_csv("data/processed/orders_model.csv")
    return train_test_split(df.drop(columns="refund_requested"), df["refund_requested"],
                            test_size=0.2, random_state=42, stratify=df["refund_requested"])


def make_pipeline(estimator, columns):
    """Fit all scaling and encoding inside each training fold."""
    numeric = NUMERIC + [c for c in columns if c.startswith(PREFIXES)]
    prep = ColumnTransformer([("numeric", StandardScaler(), numeric),
                              ("segment", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["segment"])],
                             remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def metrics(model, x, y):
    probability = model.predict_proba(x)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, prediction), "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0), "F1": f1_score(y, prediction, zero_division=0),
            "ROC AUC": roc_auc_score(y, probability)}


def train_baselines():
    x_train, x_test, y_train, y_test = split_orders()
    estimators = {
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, oob_score=True,
                                               random_state=42, n_jobs=2),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.9,
                                colsample_bytree=0.9, eval_metric="logloss", random_state=42, n_jobs=2),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, estimator in estimators.items():
        model = make_pipeline(estimator, x_train.columns)
        scores = cross_validate(model, x_train, y_train, cv=cv, scoring="roc_auc", return_train_score=True, error_score="raise")
        model.fit(x_train, y_train)
        fitted[name] = model
        rows.append({"model": name, **metrics(model, x_test, y_test),
                     "train CV AUC": scores["train_score"].mean(), "CV AUC": scores["test_score"].mean(),
                     "CV SD": scores["test_score"].std(),
                     "train-CV gap": scores["train_score"].mean() - scores["test_score"].mean()})
    table = pd.DataFrame(rows)
    best = table.loc[table["CV AUC"].idxmax(), "model"]
    joblib.dump(fitted[best], "models/model_v1.pkl")
    matrix = pd.DataFrame(confusion_matrix(y_test, fitted["Logistic regression"].predict(x_test), labels=[0, 1]),
                          columns=["predicted 0", "predicted 1"]).rename_axis("actual").reset_index()
    counts = pd.DataFrame([{"split": label, "no refund": int((y == 0).sum()), "refund": int((y == 1).sum())}
                           for label, y in [("train", y_train), ("test", y_test)]])
    sections = ["## Refund prediction baselines", "Stratified 80/20 split, seed 42.", markdown_table(counts),
                f"Always predicting no refund gives test accuracy {float((y_test == 0).mean()):.4f}. Most orders have no refund, so accuracy alone hides missed refunds. Precision, recall, F1 and ROC AUC describe performance more fully.",
                "### Test metrics and five-fold cross-validation", markdown_table(table),
                "### Logistic regression confusion matrix", markdown_table(matrix),
                "The mean training versus validation AUC gaps are " + ", ".join(
                    f"{row['model']} {row['train-CV gap']:.4f}" for _, row in table.iterrows()) +
                ". The larger forest and boosting gaps suggest more overfitting than the logistic baseline.",
                f"The untuned baseline with the highest training cross-validation AUC is {best}. The train-CV gap measures potential overfitting, with larger positive gaps suggesting it."]
    path = Path("docs/modelling_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## Refund prediction baselines")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    return table


if __name__ == "__main__":
    print(train_baselines().to_string(index=False))
