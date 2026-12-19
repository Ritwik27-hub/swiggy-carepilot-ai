"""Evaluate threshold costs and group fairness for the chosen refund model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.data import markdown_table
from src.train import split_orders


def threshold_results(y, probabilities):
    rows = []
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({"threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "precision": precision_score(y, predicted, zero_division=0),
                     "recall": recall_score(y, predicted, zero_division=0),
                     "F1": f1_score(y, predicted, zero_division=0), "cost INR": 15 * fp + 120 * fn})
    return pd.DataFrame(rows)


def write_diagnostics():
    _, x_test, _, y_test = split_orders()
    model = joblib.load("models/model_v2.pkl")
    probabilities = model.predict_proba(x_test)[:, 1]
    costs = threshold_results(y_test, probabilities)
    threshold = float(costs.loc[costs["cost INR"].idxmin(), "threshold"])
    rows = []
    for group in ["Metro", "Tier-2"]:
        mask = x_test[f"city_tier_{group}"] == 1
        y = y_test[mask]
        predicted = (probabilities[mask.to_numpy()] >= threshold).astype(int)
        rows.append({"group": group, "orders": len(y), "positives": int(y.sum()),
                     "predicted risky share": float(predicted.mean()),
                     "recall": recall_score(y, predicted, zero_division=0),
                     "precision": precision_score(y, predicted, zero_division=0)})
    fairness = pd.DataFrame(rows)
    gaps = {column: abs(float(fairness.loc[0, column] - fairness.loc[1, column]))
            for column in ["predicted risky share", "recall", "precision"]}
    report = ["## Decision threshold and cost", "False positives cost 15 INR and false negatives cost 120 INR. The brief specifies this threshold comparison on the held-out test set, which limits its independence.",
              markdown_table(costs), f"The cheapest threshold is {threshold:.1f}.",
              "## Fairness by city tier", markdown_table(fairness),
              "Absolute gaps are " + ", ".join(f"{k} {v:.4f}" for k, v in gaps.items()) + ".",
              "These gaps are indicative because Tier-2 has few positive test cases. The risk-share gap merits monitoring, the recall gap is concerning for missed refunds, and the precision gap is concerning for unnecessary reviews. None should be treated as conclusive with 18 Tier-2 positives. If gaps persist, evaluate group calibration and review thresholds with care staff while retaining human review."]
    path = Path("docs/modelling_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## Decision threshold and cost")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(report) + "\n", encoding="utf-8")
    return threshold, costs, fairness


if __name__ == "__main__":
    threshold, costs, fairness = write_diagnostics()
    print(costs.to_string(index=False))
    print(fairness.to_string(index=False))
    print("Chosen threshold:", threshold)
