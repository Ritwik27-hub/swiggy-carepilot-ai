"""Build grounded care prompts and answer them with a deterministic mock."""

from pathlib import Path
import re

REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history=None):
    """Format a question and source-tagged chunks for the mock or an LLM."""
    template = Path("prompts/system_prompt.md").read_text(encoding="utf-8")
    lines = []
    for chunk in chunks:
        tag = chunk.get("id", "MEMORY")
        text = chunk["text"]
        if text.startswith("## ") and "\n" in text:
            text = text.split("\n", 1)[1].strip()
        lines.append(f"[{tag}] {text.replace(chr(10), ' ')}")
    context = "\n".join(lines) if lines else "No relevant context."
    return (f"Goal:\nAnswer the care question using the supplied context.\nQuestion: {query}\n"
            f"History: {history or []}\nContext:\n{context}\n"
            "Constraint:\nAnswer only from the context, cite the source, and keep the answer under 80 words. "
            f"If the context does not contain the answer, say exactly {REFUSAL}\n"
            "Format:\nConcise answer followed by [PXX] or [MEMORY].\n"
            f"Example:\n{template.split('Example:', 1)[1].strip()}")


def mock_llm(prompt):
    """Return the first supplied context passage with its source, or refuse."""
    match = re.search(r"\nContext:\n(.*?)\nConstraint:", prompt, flags=re.DOTALL)
    if not match:
        return REFUSAL
    first = match.group(1).splitlines()[0] if match.group(1) else ""
    source = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not source:
        return REFUSAL
    tag, text = source.groups()
    text = re.sub(r"^##\s+P\d{2}\s*-\s*.*?\s+(?=[A-Z])", "", text, count=1) if text.startswith("## ") else text
    # Keep the answer below 80 words, even for longer tool or memory results.
    return " ".join(text.split()[:76]) + f" [{tag}]"
