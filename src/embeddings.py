"""Shared CPU sentence embeddings for ticket and policy components."""

from functools import lru_cache
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache" / "huggingface"))

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def sentence_model():
    """Load the public MiniLM model, caching its files within the project."""
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def embed(texts):
    return sentence_model().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
