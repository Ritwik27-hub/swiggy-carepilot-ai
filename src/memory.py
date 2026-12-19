"""Conversation buffer, extracted facts and vector recall for one session."""

import re

from src.embeddings import embed
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.turn = 0

    def update_facts(self, text, order_id=None):
        name = re.search(r"\b(?:my name is|i am)\s+([a-z]+)(?=\s+from\b|[.,!?]|$)", text, re.I)
        city = re.search(r"\bfrom\s+([a-z]+(?:\s+[a-z]+)?)(?=[.,!?]|$)", text, re.I)
        if name:
            self.facts["name"] = name.group(1).title()
        if city and name:
            self.facts["city"] = city.group(1).title()
        if order_id:
            self.facts["last_order_id"] = order_id.upper()

    def add_turn(self, user_text, ai_text):
        """Store a user turn for recall and both messages in the full buffer."""
        self.turn += 1
        vector = embed([user_text])[0]
        self.vectors.append({"turn": self.turn, "text": user_text, "vector": vector})
        self.buffer.extend([{"role": "user", "text": user_text}, {"role": "AI", "text": ai_text}])

    def recall(self, query, k=2):
        """Return the most similar past user turns with their cosine scores."""
        if not self.vectors:
            return []
        vector = embed([query])[0]
        scored = [{"turn": item["turn"], "text": item["text"], "score": cosine_sim(vector, item["vector"])}
                  for item in self.vectors]
        return sorted(scored, key=lambda item: (-item["score"], item["turn"]))[:k]

    def history_for_prompt(self):
        """Return the newest messages fitting the approximate word-token budget."""
        selected, count = [], 0
        for entry in reversed(self.buffer):
            size = len(entry["text"].split())
            if count + size > MAX_CONTEXT_TOKENS:
                break
            selected.append(entry)
            count += size
        return list(reversed(selected))
