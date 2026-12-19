"""Compare ticket classifiers and document representative errors."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from src.data import markdown_table
from src.text import class_metrics, load_classifier, split_tickets
from src.ticket_nn import LABELS, network_probabilities

CAUSES = {
    "T0596": "A wrong-item distractor follows the refund complaint.",
    "T0547": "The payment-failure clause shares bank and balance vocabulary with refunds.",
    "T0514": "The app-crash distractor adds strong account-related words.",
    "T0177": "The delivery distractor competes with the missing-item phrase.",
    "T0744": "The app-crash clause competes with the food hygiene complaint.",
    "T0091": "The blank-screen distractor competes with the delayed-delivery wording.",
    "T0836": "The delivery-partner distractor competes with the KYC complaint.",
    "T0685": "The missing-item clause distracts from the spilled-food complaint.",
    "T0756": "The wallet-payment distractor competes with the address-update request.",
}


def compare():
    _, test = split_tickets()
    tfidf = load_classifier().predict(test["ticket_text"])
    neural = [LABELS[i] for i in network_probabilities(test["ticket_text"].tolist()).argmax(axis=1)]
    a = class_metrics(test["category"], tfidf, LABELS)[["category", "F1"]].rename(columns={"F1": "TF-IDF F1"})
    b = class_metrics(test["category"], neural, LABELS)[["category", "F1"]].rename(columns={"F1": "MLP F1"})
    table = a.merge(b, on="category")
    macro_a = f1_score(test["category"], tfidf, average="macro")
    macro_b = f1_score(test["category"], neural, average="macro")
    errors = test.assign(TF_IDF=tfidf, MLP=neural)
    errors = errors[(errors["category"] != errors["TF_IDF"]) | (errors["category"] != errors["MLP"])].copy()
    errors["mlp_error"] = errors["category"] != errors["MLP"]
    errors = errors.sort_values(["mlp_error", "ticket_id"], ascending=[False, True])
    errors["likely cause"] = errors["ticket_id"].map(CAUSES).fillna("Ambiguous wording or competing complaint.")
    report = ["## Classifier comparison", markdown_table(table),
              f"Macro-F1 is {macro_a:.4f} for TF-IDF and {macro_b:.4f} for the MLP. The MLP is chosen for routing because it has the higher test macro-F1 on this fixed exercise split.",
              "### Error analysis", "MLP errors are listed first, followed by additional TF-IDF errors.",
              markdown_table(errors[["ticket_id", "ticket_text", "category", "TF_IDF", "MLP", "likely cause"]]),
              "Most errors contain a second complaint, which can introduce strong vocabulary from another category."]
    path = Path("docs/text_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## Classifier comparison")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(report) + "\n", encoding="utf-8")
    return macro_a, macro_b, len(errors)


if __name__ == "__main__":
    print(compare())
