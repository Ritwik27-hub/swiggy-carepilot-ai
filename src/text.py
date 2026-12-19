"""Clean ticket text, train a TF-IDF classifier and route new tickets."""

from functools import lru_cache
from pathlib import Path
import math
import re
import unicodedata

import joblib
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import markdown_table, read_tickets

STEMMER = SnowballStemmer("english")
STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Lowercase, remove URLs, social tags and order IDs, then tokenize words."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"\b(?:order\s+)?ord\d+\b", " ", text)
    return " ".join(re.findall(r"[a-z]+", text))


def preprocess(text):
    """Remove English stop words and apply Snowball stemming."""
    return " ".join(STEMMER.stem(word) for word in clean_text(text).split() if word not in STOP_WORDS)


def tfidf_manual(corpus, doc_index, term):
    """Compute unsmoothed term frequency times log(N / document frequency)."""
    docs = [doc.split() for doc in corpus]
    if not docs or not docs[doc_index]:
        return 0.0
    df = sum(term in doc for doc in docs)
    if not df:
        return 0.0
    return docs[doc_index].count(term) / len(docs[doc_index]) * math.log(len(docs) / df)


def split_tickets():
    tickets = read_tickets("data/raw/tickets.csv")
    return train_test_split(tickets, test_size=0.2, random_state=42, stratify=tickets["category"])


def class_metrics(y, predicted, labels):
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=labels, zero_division=0)
    return pd.DataFrame({"category": labels, "precision": precision, "recall": recall, "F1": f1, "support": support})


@lru_cache(maxsize=1)
def load_classifier():
    return joblib.load("models/tickets_tfidf_v1.pkl")


def classify_ticket(text):
    """Return the predicted category and its probability."""
    from src.ticket_nn import LABELS, network_probabilities

    probabilities = network_probabilities([text])[0]
    index = probabilities.argmax()
    return LABELS[index], float(probabilities[index])


def train_tfidf():
    tickets = read_tickets("data/raw/tickets.csv")
    corpus = tickets["ticket_text"].map(preprocess).tolist()
    bow = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False).fit_transform(corpus)
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False).fit_transform(corpus)
    vocab = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False).fit(corpus).get_feature_names_out()
    index = next(i for i, doc in enumerate(corpus) if "refund" in doc.split())
    term = "refund"
    words = corpus[index].split()
    df = sum(term in doc.split() for doc in corpus)
    top = sorted(((word, tfidf_manual(corpus, index, word)) for word in set(words)), key=lambda pair: (-pair[1], pair[0]))[:5]
    train, test = split_tickets()
    model = Pipeline([("tfidf", TfidfVectorizer(preprocessor=preprocess, tokenizer=str.split, token_pattern=None, lowercase=False)),
                      ("logistic", LogisticRegression(max_iter=2000, random_state=42))])
    model.fit(train["ticket_text"], train["category"])
    predicted = model.predict(test["ticket_text"])
    labels = sorted(tickets["category"].unique())
    matrix = pd.DataFrame(confusion_matrix(test["category"], predicted, labels=labels), columns=labels)
    matrix.insert(0, "actual", labels)
    metrics = class_metrics(test["category"], predicted, labels)
    joblib.dump(model, "models/tickets_tfidf_v1.pkl")
    examples = pd.DataFrame({"original": tickets["ticket_text"].head(5), "cleaned": tickets["ticket_text"].head(5).map(clean_text)})
    counts = tickets["category"].value_counts().rename_axis("category").reset_index(name="count")
    report = ["# Ticket classification report", "## Cleaning", markdown_table(examples),
              "Snowball stemming follows stop-word removal. For example, delivered becomes deliv, charged becomes charg, and missing becomes miss. Lemmatization would generally retain the dictionary forms deliver, charge, and missing.",
              "## Bag of words and TF-IDF", f"Vocabulary size: {len(vocab)}. BoW shape: {bow.shape}, zeros: {100 * (1 - bow.nnz / (bow.shape[0] * bow.shape[1])):.2f}%. TF-IDF shape: {tfidf.shape}, zeros: {100 * (1 - tfidf.nnz / (tfidf.shape[0] * tfidf.shape[1])):.2f}%.",
              f"Manual example uses ticket {tickets.iloc[index]['ticket_id']}. The term {term} occurs {words.count(term)} times among {len(words)} tokens and in {df} of {len(corpus)} documents. TF = {words.count(term)}/{len(words)} = {words.count(term)/len(words):.4f}. IDF = log({len(corpus)}/{df}) = {math.log(len(corpus)/df):.4f}. Product = {tfidf_manual(corpus, index, term):.4f}.",
              markdown_table(pd.DataFrame(top, columns=["term", "manual TF-IDF"])), "## Class balance", markdown_table(counts),
              "## TF-IDF logistic regression", f"Test macro-F1: {f1_score(test['category'], predicted, average='macro'):.4f}.",
              markdown_table(metrics), "### Confusion matrix", markdown_table(matrix)]
    Path("docs/text_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return model, test, predicted, metrics


if __name__ == "__main__":
    _, _, _, metrics = train_tfidf()
    print(metrics.to_string(index=False))
