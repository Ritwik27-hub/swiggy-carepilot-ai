"""Evaluate policy retrieval on the twelve labelled questions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.data import markdown_table
from src.embeddings import embed
from src.llm import REFUSAL
from src.rag import MIN_SCORE, add_vectors, answer, build_store, cosine_sim, fixed_chunker, keyword_score

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees", "How do I invest in mutual funds?"]


def rank(vector, chunks):
    return sorted(chunks, key=lambda c: (-cosine_sim(vector, c["vector"]), c["id"]))


def overlaps(chunk, section, text):
    start, end = max(chunk["start"], section["start"]), min(chunk["end"], section["end"])
    return start < end and bool(text[start:end].strip())


def evaluate_retrieval():
    text = Path("data/raw/policies.md").read_text(encoding="utf-8")
    sections = build_store()
    fixed = add_vectors(fixed_chunker(text))
    vectors = embed([q for q, _ in QUESTIONS] + OUT_OF_SCOPE)
    pairs = [(sections[i]["vector"], sections[j]["vector"]) for i in range(len(sections)) for j in range(i)]
    differences = [abs(cosine_sim(a, b) - float(cosine_similarity([a], [b])[0, 0])) for a, b in pairs]
    rows = []
    for (query, expected), vector in zip(QUESTIONS, vectors):
        semantic = rank(vector, sections)
        fixed_rank = rank(vector, fixed)
        keyword = sorted(sections, key=lambda c: (-keyword_score(query, c["text"]), c["id"]))
        section = next(c for c in sections if c["id"] == expected)
        rows.append({"question": query, "correct": expected, "section top 1": semantic[0]["id"],
                     "section hit 1": semantic[0]["id"] == expected, "section hit 3": any(c["id"] == expected for c in semantic[:3]),
                     "fixed top 1": fixed_rank[0]["id"], "fixed hit 1": overlaps(fixed_rank[0], section, text),
                     "fixed hit 3": any(overlaps(c, section, text) for c in fixed_rank[:3]),
                     "keyword top 1": keyword[0]["id"], "keyword hit 1": keyword[0]["id"] == expected,
                     "keyword hit 3": any(c["id"] == expected for c in keyword[:3]), "top score": cosine_sim(vector, semantic[0]["vector"])})
    outside = [{"question": q, "top policy": rank(v, sections)[0]["id"],
                "top score": cosine_sim(v, rank(v, sections)[0]["vector"])} for q, v in zip(OUT_OF_SCOPE, vectors[len(QUESTIONS):])]
    examples = []
    for c in fixed:
        start, end = c["start"], c["end"]
        if (start > 0 and text[start - 1].isalpha() and text[start].isalpha()) and (end < len(text) and text[end - 1].isalpha() and text[end].isalpha()):
            examples.append({"chunk": c["id"], "start excerpt": repr(c["text"][:35]), "end excerpt": repr(c["text"][-35:])})
    return pd.DataFrame(rows), pd.DataFrame(outside), pd.DataFrame(examples[:3]), len(sections), len(fixed), max(differences), len(pairs)


def write_report():
    rows, outside, examples, n_sections, n_fixed, difference, pairs = evaluate_retrieval()
    methods = []
    for method in ["section", "fixed", "keyword"]:
        one, three = int(rows[f"{method} hit 1"].sum()), int(rows[f"{method} hit 3"].sum())
        methods.append({"method": method, "hit@1": f"{one}/12 ({one / 12:.1%})", "hit@3": f"{three}/12 ({three / 12:.1%})"})
    successes = rows[(rows["section hit 1"]) & (~rows["keyword hit 1"])]
    failures = rows[~rows["section hit 1"]]
    gaps = {"P02": "Bank-account wording differs from refund approval and payment-method wording.",
            "P03": "Raita and forgot do not appear in the missing-item policy.",
            "P05": "Debited and did not go through express a failed payment indirectly.",
            "P06": "Pay by cash differs from the Cash on Delivery heading.",
            "P08": "Coupons is a synonym for promo codes."}
    success_table = successes[["question", "correct", "keyword top 1"]].copy()
    success_table["likely vocabulary gap"] = success_table["correct"].map(gaps).fillna("Question wording differs from the policy heading.")
    failure_table = failures[["question", "correct", "section top 1"]].copy()
    reasons = {"P01": "Food and arrival resemble food-quality wording, while compensation is implicit.",
               "P12": "The general unresolved issue wording lacks the policy's explicit escalation terms."}
    failure_table["likely reason"] = failure_table["correct"].map(reasons).fillna("The query is ambiguous.")
    outside["answer"] = [answer(q) for q in OUT_OF_SCOPE]
    refused_inside = sum(answer(q) == REFUSAL for q, _ in QUESTIONS)
    correct_citations = sum(f"[{policy}]" in answer(q) for q, policy in QUESTIONS)
    report = ["# Policy retrieval report", "## Chunking", f"Section chunks: {n_sections}. Fixed-size 200-character chunks: {n_fixed}.",
              "The following fixed chunks start and end inside words. This splits meaning across chunks and can weaken retrieval.", markdown_table(examples),
              "## Cosine verification", f"Compared {pairs} section-vector pairs with scikit-learn. Largest absolute difference: {difference:.3e}.",
              "## Retrieval evaluation", "Fixed chunks count as hits when they overlap the correct section. The keyword baseline counts distinct non-stopword query terms in each section. Ties use chunk ID.",
              markdown_table(pd.DataFrame(methods)),
              markdown_table(rows[["question", "correct", "section top 1", "fixed top 1", "keyword top 1", "top score"]]),
              "### Keyword failures recovered by semantic retrieval", markdown_table(success_table),
              "### Semantic top-one failures", markdown_table(failure_table),
              "## Refusal threshold", f"MIN_SCORE = {MIN_SCORE:.2f}. The lowest in-scope top score is {rows['top score'].min():.4f}; the highest out-of-scope score is {outside['top score'].max():.4f}. The threshold separates these examples. It was chosen on this small evaluation set and needs independent validation.",
              markdown_table(outside), f"Out-of-scope refusals: {int((outside['answer'] == REFUSAL).sum())}/3. In-scope questions wrongly refused: {refused_inside}/12. Correct policy citations: {correct_citations}/12.",
              "## Retrieval and fine-tuning", "\n".join([
                  "Policy thresholds and timelines can change frequently.",
                  "Retrieval uses the current handbook when answering.",
                  "A policy update requires rebuilding the affected index.",
                  "The retrieved passage provides a source for review.",
                  "Retraining after every policy change would cost time and require new evaluation.",
                  "Retrieval can still select an incorrect passage, so its results need monitoring.",
                  "Refund-risk prediction benefits from a trained model because it learns patterns from labelled orders.",
                  "A handbook search alone cannot estimate a probability for a new order."])]
    Path("docs/rag_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_report()
    print("Wrote docs/rag_report.md")
