"""Shared CPU sentence embeddings for ticket and policy components."""

from functools import lru_cache
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache" / "huggingface"))

from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError


@lru_cache(maxsize=1)
def sentence_model():
    """Load the public MiniLM model, caching its files within the project."""
    try:
        location = snapshot_download("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    except LocalEntryNotFoundError:
        location = "sentence-transformers/all-MiniLM-L6-v2"
    return SentenceTransformer(location, device="cpu")


def embed(texts):
    return sentence_model().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
