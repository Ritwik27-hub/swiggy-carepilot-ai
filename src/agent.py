"""A single care agent with explicit routing, validation and session memory."""

import json
import re

from src import tools
from src.llm import build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.rag import MIN_SCORE
from src.text import classify_ticket

ORDER_CANDIDATE = re.compile(r"\bORD(?=[A-Z0-9_]*\d)[A-Z0-9_]*\b", re.I)
LATENESS = re.compile(r"\blate\b|\blateness\b|\bdelay\w*|\bcompensat\w*", re.I)
RISK = re.compile(r"\brisk\b|\blikely\b.*\brefund\b|\brefund\b.*\bprobab", re.I)
POLICY = re.compile(r"\bpolicy\b|\btimeline\b|\brefund\b|\bcancel\w*|\bpromo\w*|\bcoupon\w*|\bmobile\b|\bnumber\b|\bgold\b|\bdelivery\s+fee\b|\bcash\b|\bapp\b|\bpayment\b|\bescalat\w*", re.I)
RECALL = re.compile(r"\bwhat did i ask\b|\bearlier\b|\bpreviously\b", re.I)
FACTS = re.compile(r"\bremind me\b|\bwhat is my name\b|\bwhich order\b|\bwhat is my city\b", re.I)


def run_agent(message, session):
    """Return an answer, tool trace and memory diagnostics for one message."""
    if not isinstance(session, Memory):
        raise TypeError("session must be a Memory instance")
    message = str(message or "")
    history = session.history_for_prompt()
    token_count = sum(len(item["text"].split()) for item in history)
    dropped = len(history) < len(session.buffer)
    trace, recalled = [], []
    category = None

    def call(name, argument, thought):
        result = getattr(tools, name)(argument)
        trace.append({"thought": thought, "action": name, "action_input": argument, "observation": result})
        return result

    def finish(answer):
        session.add_turn(message, answer)
        return {"answer": answer, "trace": trace, "category": category, "buffer_tokens": token_count,
                "older_turns_dropped": dropped, "recalled_turns": recalled}

    def grounded(chunks):
        evidence = [{"id": "TOOL", "text": json.dumps(entry, ensure_ascii=False)} for entry in trace] if chunks else []
        memory_context = {"buffer": history, "key_facts": session.facts, "recalled_turns": recalled}
        return mock_llm(build_prompt(message, chunks + evidence, memory_context))

    if not message.strip():
        return finish("Please enter a message so I can help.")
    ids = [match.group().upper() for match in ORDER_CANDIDATE.finditer(message)]
    unusual = re.findall(r"\bORD[A-Z_]+\b", message)
    if any(word not in {"ORDER", "ORDERS", "ORDERING", "ORDINARY"} for word in unusual):
        return finish("Please provide a valid order ID in the format ORD followed by six digits.")
    if any(not tools.ORDER_PATTERN.fullmatch(order_id) for order_id in ids):
        return finish("Please provide a valid order ID in the format ORD followed by six digits.")

    category, _ = classify_ticket(message)
    order_id = ids[0] if ids else session.facts.get("last_order_id") if LATENESS.search(message) else None
    details = None
    if order_id:
        details = call("get_order_details", order_id, "Verify the order before using order-specific tools.")
        if "error" in details:
            return finish("I couldn't find that order. Please check the order ID and try again.")
    session.update_facts(message, order_id if ids and details else None)

    if RECALL.search(message):
        recalled = session.recall(message, k=2)
        if not recalled:
            return finish(grounded([]))
        best = recalled[0]
        return finish(grounded([{"id": "MEMORY", "text": f"Earlier, in turn {best['turn']}, you asked: {best['text']}"}]))
    if FACTS.search(message):
        facts = session.facts
        parts = []
        if "order" in message.lower() and facts.get("last_order_id"):
            parts.append(f"Your order was {facts['last_order_id']}.")
        if "name" in message.lower() and facts.get("name"):
            parts.append(f"Your name is {facts['name']}.")
        if "city" in message.lower() and facts.get("city"):
            parts.append(f"Your city is {facts['city']}.")
        return finish(grounded([{"id": "MEMORY", "text": " ".join(parts)}] if parts else []))

    context = []
    if details:
        compensation = call("check_delay_compensation", order_id, "Apply P01 to the verified order's delivery delay.")
        context.append({"id": compensation["policy_id"], "text":
                        f"Order {order_id} was {compensation['delay_min']} minutes late. "
                        f"The compensation is INR {compensation['compensation_inr']}."})
        if RISK.search(message):
            risk = call("predict_refund_risk", order_id, "Estimate refund risk for the requested order.")
            context.insert(0, {"id": "RISK", "text": f"The estimated refund probability for {order_id} is "
                               f"{risk['risk_probability']:.1%}, with threshold {risk['threshold']:.2f}. "
                               f"Human review flag: {risk['flag']}."})
    policy_question = bool(POLICY.search(message)) and (not details or not LATENESS.search(message))
    if details and RISK.search(message) and not re.search(r"\bpolicy\b|\btimeline\b|\bhow long\b", message, re.I):
        policy_question = False
    if not details and category in {"late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status", "food_quality", "app_or_account"}:
        policy_question = policy_question or "?" in message
    if policy_question:
        result = call("search_policy", message, "Find the handbook passage for the policy question.")
        results = result["results"]
        if results and results[0]["score"] >= MIN_SCORE:
            context.insert(0, results[0])
    if not context and re.search(r"\b(?:hi|hello|hey)\b", message, re.I):
        name = session.facts.get("name")
        context = [{"id": "MEMORY", "text": f"Hello, {name}. How can I help?" if name else "Hello. How can I help?"}]
    return finish(grounded(context))
