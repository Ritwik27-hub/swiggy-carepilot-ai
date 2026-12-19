"""Train a small CPU neural classifier on MiniLM ticket embeddings."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, f1_score

from src.data import markdown_table, read_tickets
from src.embeddings import embed
from src.text import class_metrics, clean_text, split_tickets


class TicketNetwork(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.2),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, classes))

    def forward(self, x):
        return self.layers(x)


LABELS = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status", "wrong_or_missing_item"]


@lru_cache(maxsize=1)
def load_network():
    model = TicketNetwork(len(LABELS))
    model.load_state_dict(torch.load("models/tickets_mlp_v1.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model


def network_probabilities(texts):
    with torch.no_grad():
        vectors = embed([clean_text(text) for text in texts])
        return torch.softmax(load_network()(torch.tensor(vectors, dtype=torch.float32)), dim=1).numpy()


def train_network():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    tickets = read_tickets("data/raw/tickets.csv")
    train, test = split_tickets()
    labels = sorted(tickets["category"].unique())
    vectors = embed(tickets["ticket_text"].map(clean_text))
    assert vectors.shape == (len(tickets), 384)
    targets = tickets["category"].map({label: i for i, label in enumerate(labels)}).to_numpy()
    x = torch.tensor(vectors, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    loader = DataLoader(TensorDataset(x[train.index], y[train.index]), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    model = TicketNetwork(len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(1, 101):
        model.train()
        total = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        if epoch % 10 == 0:
            losses.append({"epoch": epoch, "training loss": total / len(train)})
    model.eval()
    with torch.no_grad():
        logits = model(x[test.index])
        predicted = [labels[i] for i in logits.argmax(dim=1).tolist()]
        test_loss = criterion(logits, y[test.index]).item()
    torch.save(model.state_dict(), "models/tickets_mlp_v1.pt")
    metrics = class_metrics(test["category"], predicted, labels)
    matrix = pd.DataFrame(confusion_matrix(test["category"], predicted, labels=labels), columns=labels)
    matrix.insert(0, "actual", labels)
    report = ["## MiniLM and PyTorch network", "MiniLM produces 384-dimensional lightly cleaned, unstemmed embeddings. The network uses 128 and 64 hidden units with ReLU, dropout 0.2, Adam at 0.001 and cross-entropy on logits. Dropout helps limit overfitting.",
              markdown_table(pd.DataFrame(losses)), f"Test loss in evaluation mode: {test_loss:.4f}. Test macro-F1: {f1_score(test['category'], predicted, average='macro'):.4f}.",
              markdown_table(metrics), "### Confusion matrix", markdown_table(matrix),
              "The training loss falls over the recorded epochs. Compare the held-out loss with the final training loss to assess the generalization gap."]
    path = Path("docs/text_report.md")
    existing = path.read_text(encoding="utf-8").split("\n## MiniLM and PyTorch network")[0].rstrip()
    path.write_text(existing + "\n\n" + "\n\n".join(report) + "\n", encoding="utf-8")
    return test, predicted, metrics


if __name__ == "__main__":
    _, _, metrics = train_network()
    print(metrics.to_string(index=False))
