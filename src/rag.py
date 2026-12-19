"""Split the care handbook, store embeddings and retrieve policy passages."""

import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.embeddings import embed

STORE_PATH = Path("data/processed/policy_sections.json")
MIN_SCORE = 0.2


def section_chunker(text):
    """Return policy sections with their positions in the original handbook."""
    matches = list(re.finditer(r"^## (P\d{2})\b.*$", text, flags=re.MULTILINE))
    chunks = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunks.append({"id": match.group(1), "text": text[start:end].strip(), "start": start, "end": end})
    return chunks


def fixed_chunker(text, size=200):
    """Split by character count, retaining offsets for evaluation."""
    if size < 1:
        raise ValueError("Chunk size must be positive")
    return [{"id": f"F{i // size + 1:03d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def cosine_sim(a, b):
    """Compute cosine similarity from the dot product and vector norms."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def add_vectors(chunks):
    vectors = embed([chunk["text"] for chunk in chunks])
    return [{**chunk, "vector": vector.tolist()} for chunk, vector in zip(chunks, vectors)]


def build_store():
    text = Path("data/raw/policies.md").read_text(encoding="utf-8")
    sections = add_vectors(section_chunker(text))
    STORE_PATH.write_text(json.dumps(sections, ensure_ascii=False), encoding="utf-8")
    return sections


def load_store():
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def retrieve(query, k=3, store=None):
    """Return the highest-scoring policy chunks in descending cosine order."""
    if store is None:
        store = load_store()
    vector = embed([query])[0]
    scored = [{"id": chunk["id"], "text": chunk["text"], "score": cosine_sim(vector, chunk["vector"])} for chunk in store]
    return sorted(scored, key=lambda chunk: (-chunk["score"], chunk["id"]))[:k]


def keyword_score(query, text):
    def words(value):
        return set(re.findall(r"[a-z0-9]+", value.lower())) - set(ENGLISH_STOP_WORDS)
    return len(words(query) & words(text))


def answer(query):
    """Answer from the best policy passage when its score is sufficient."""
    from src.llm import build_prompt, mock_llm

    chunks = retrieve(query, k=3)
    context = chunks if chunks and chunks[0]["score"] >= MIN_SCORE else []
    return mock_llm(build_prompt(query, context))


if __name__ == "__main__":
    print("Stored", len(build_store()), "policy sections")
